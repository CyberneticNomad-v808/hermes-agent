"""A worker prune's held-row fence sends each digest-stamped row as its identity and digest (#150588).

The owner compares a held row that carries its stored-row digest by that digest alone, so the row's
body (a long reasoning or tool result) must not travel again inside the ``compression.archive``
receipt: that copy doubled the prune and pushed it past the worker journal's cap (``outbox_full``).
"""
import pytest

from persistence.sqlite._state.errors import HeldRowRewrittenError
from persistence.sqlite.conversation._store.messages import get_messages_as_conversation
from tests.persistence_sqlite.workers._runtime_worker import worker as worker  # noqa: PLC0414 -- the self-alias is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import


def _flushed(store, big):
    """Live dicts after the transcript flush: the owner's row stamps (``_row_id``, digest) on each."""
    from agent.transcript_repair import sync_flushed_message_markers
    live = [{'role': 'user', 'content': 'question'}, {'role': 'assistant', 'content': big},
            {'role': 'user', 'content': 'next'}]
    rows = [dict(m) for m in live]
    store.append_messages_batch('owned', rows)
    sync_flushed_message_markers(live, rows)
    return live


def test_prune_of_a_large_row_fits_the_journal_and_lands(worker):
    _, store = worker
    live = _flushed(store, 'r' * 300_000)
    # Room for the pruned replacement, not for a second copy of the large row's body.
    store.max_bytes = 200_000
    sent, apply = [], store._apply

    def recording(operation, payload=None, *args, **kwargs):
        if operation == 'compression.archive':
            sent.append(payload)
        return apply(operation, payload, *args, **kwargs)

    store._apply = recording
    pruned = [dict(live[0]), dict(live[1], content='[pruned]'), dict(live[2])]
    store.archive_and_compact('owned', pruned, held_for_cas=live)
    held = sent[0]['held_for_cas']
    assert len(held) == 3 and all('content' not in row and row['_db_row_snapshot'] for row in held)
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['question', '[pruned]', 'next']
    assert store.failure is None


def test_slim_held_rows_still_refuse_a_rewritten_row(worker):
    persistence, store = worker
    live = _flushed(store, 'answer')
    # Another writer rewrote the row since this worker read it: the digest no longer matches.
    live[1]['_db_row_snapshot'] = 'stale-digest'
    with pytest.raises(HeldRowRewrittenError):
        store.archive_and_compact('owned', [dict(m) for m in live], held_for_cas=live)
    rows = get_messages_as_conversation(persistence.holder(), 'owned')
    assert [m['content'] for m in rows] == ['question', 'answer', 'next']


def _owner_wire(persistence, store):
    """The worker's RPC through the gateway's ``worker.persist`` boundary: an owner refusal arrives
    as the reason string alone, exactly as ``WorkerRPC`` raises it from the JSON-RPC error."""
    from agent.runtime_session_store import WorkerPersistenceError
    from gateway.session_worker import persist_tracked
    from persistence.core.errors import AuthorityRefusal

    def rpc(method, **params):
        try:
            return persist_tracked(persistence, ('fixture', 'worker', 0, params['sequence']), **params)
        except AuthorityRefusal as exc:
            raise WorkerPersistenceError(exc.reason) from exc

    store.rpc = rpc


def _lost_race(store):
    """Rows this worker holds, then another surface's compaction wins before this one commits."""
    from agent.context_compressor import stamp_db_persisted_markers
    store.append_messages_batch('owned', [{'role': 'user', 'content': 'old'},
                                          {'role': 'assistant', 'content': 'answer'},
                                          {'role': 'user', 'content': 'next'}])
    held = store.get_messages_as_conversation('owned', repair_alternation=True)
    stamp_db_persisted_markers(held)
    return held


def test_stale_micro_compaction_over_the_wire_is_discarded_and_the_next_flush_keeps_the_winner(worker):
    from agent.context_compressor import ContextCompressor
    from agent.session_persistence import SessionPersistenceMixin

    persistence, store = worker
    _owner_wire(persistence, store)
    held = _lost_race(store)
    cc = object.__new__(ContextCompressor)
    cc._session_db, cc._session_id = store, 'owned'
    skip, watermark = cc._micro_start_watermark(held)
    assert not skip and watermark
    store.archive_and_compact('owned', [{'role': 'user', 'content': 'winner'}])
    cc._micro_compact_rolling_summary = 'LOSER'
    result = cc._splice_micro_compact_result(held, 1, 2)
    assert cc._sync_micro_compact_to_db(result, held=held, start_watermark=watermark) is False
    assert store.failure is None and not store.journal['pending']
    class WorkerAgent(SessionPersistenceMixin):
        _session_db = store
        session_id = 'owned'
        _session_db_created = True

    agent = WorkerAgent()
    agent._flush_messages_to_session_db_unlocked(held, held)
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['winner']


def test_stale_proactive_prune_over_the_wire_skips_and_leaves_the_store_writable(worker, tmp_path, monkeypatch):
    import json
    from unittest.mock import patch

    from agent.context_compressor import ContextCompressor, stamp_db_persisted_markers

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    persistence, store = worker
    _owner_wire(persistence, store)
    rows: list[dict] = [{'role': 'user', 'content': 'read them'}]
    for i in range(8):
        call = {'id': f'call_{i}', 'type': 'function', 'function': {'name': 'read_file', 'arguments': json.dumps({'path': f'f{i}'})}}
        rows += [{'role': 'assistant', 'content': '', 'tool_calls': [call]},
                 {'role': 'tool', 'tool_call_id': f'call_{i}', 'content': f'{i}\n' + 'x' * 12_000}]
    store.append_messages_batch('owned', [dict(m) for m in rows])
    held = [{'role': 'system', 'content': 'sys'}, *store.get_messages_as_conversation('owned', repair_alternation=True)]
    stamp_db_persisted_markers(held[1:])
    with patch('agent.context_compressor.get_model_context_length', return_value=1_000_000):
        cc = ContextCompressor(model='test', quiet_mode=True, protect_first_n=2, protect_last_n=4,
                               proactive_prune_tokens=1_000, proactive_prune_min_result_chars=1_000,
                               proactive_prune_min_reclaim_tokens=1_000)
    cc.bind_session_state(session_db=store, session_id='owned')
    store.archive_and_compact('owned', [{'role': 'user', 'content': 'winner'}])
    pruned, count = cc.prune_tool_results_only(held, current_tokens=100_000)
    assert (pruned, count) == (held, 0)
    # A known refusal wrote nothing, so the originals it archived for the stubs are retired too.
    assert not any((tmp_path / 'cache' / 'pruned').glob('*'))
    assert store.failure is None and not store.journal['pending']
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'after'}])
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['winner', 'after']


def test_stale_archive_releases_the_journal_and_lease(worker):
    from agent.runtime_session_store import WorkerPersistenceError
    from persistence.core.errors import HeldRowRewritten

    persistence, store = worker
    _owner_wire(persistence, store)
    _flushed(store, 'answer')
    held = store.get_messages_as_conversation('owned', repair_alternation=True)
    store.archive_and_compact('owned', [{'role': 'user', 'content': 'first summary'}])
    assert store.try_acquire_compression_lock('owned', 'second')
    seq = store.journal['next_sequence']
    with pytest.raises(WorkerPersistenceError, match='stale_compaction') as refused:
        store.archive_and_compact('owned', [{'role': 'user', 'content': 'stale summary'}],
                                  lock_holder='second', covered_ids=[], unresolved_held=held)
    # The compressors read the typed conflict, so the losing pass is discarded rather than flushed.
    assert isinstance(refused.value, HeldRowRewritten)
    assert store.failure is None and not store.journal['pending'] and store.journal['next_sequence'] == seq
    store.release_compression_lock('owned', 'second')
    assert store.get_compression_lock_holder('owned') is None
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'still writable'}])
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['first summary', 'still writable']

def _archive_left_pending_then_overtaken(persistence, store, failure):
    """A worker archive whose send fails with *failure* stays journaled; then another surface's
    compaction commits, so replaying the archive is refused as ``stale_compaction``."""
    from persistence.sqlite.conversation._store.messages import archive_and_compact

    _flushed(store, 'answer')
    held = store.get_messages_as_conversation('owned', repair_alternation=True)
    wire = store.rpc

    def failing(method, **params):
        if params.get('operation') == 'compression.archive':
            raise failure
        return wire(method, **params)

    store.rpc = failing
    with pytest.raises(type(failure)):
        store.archive_and_compact('owned', [{'role': 'user', 'content': 'loser'}],
                                  covered_ids=[], unresolved_held=held)
    store.rpc = wire
    assert [e['operation'] for e in store.journal['pending']] == ['compression.archive']
    archive_and_compact(persistence.holder(), 'owned', [{'role': 'user', 'content': 'winner'}])


def test_reopening_over_a_stale_pending_archive_drops_it_and_starts(worker, tmp_path):
    from agent.runtime_session_store import RuntimeSessionStore

    persistence, store = worker
    _owner_wire(persistence, store)
    _archive_left_pending_then_overtaken(persistence, store, ConnectionError('owner gone'))
    scope, rpc = dict(store.scope), store.rpc
    store._outbox_owner.close()  # the worker process died with the archive still journaled

    def unreachable(method, **params):
        raise ConnectionError('owner still gone')

    # Any other replay failure still aborts the reopen and keeps the entry for the next one.
    with pytest.raises(ConnectionError):
        RuntimeSessionStore(unreachable, scope, tmp_path / 'outbox')
    reopened = RuntimeSessionStore(rpc, scope, tmp_path / 'outbox')
    try:
        assert reopened.failure is None and not reopened.journal['pending']
        reopened.append_messages_batch('owned', [{'role': 'assistant', 'content': 'after'}])
        assert [m['content'] for m in reopened.get_messages_as_conversation('owned')] == ['winner', 'after']
    finally:
        reopened.close()


def test_write_after_a_refusal_drops_a_stale_archive_and_lands_once(worker):
    from agent.runtime_session_store import WorkerHeldRowRewritten, WorkerRPCRefused

    persistence, store = worker
    _owner_wire(persistence, store)
    _archive_left_pending_then_overtaken(persistence, store, WorkerRPCRefused('busy'))
    store.append_messages_batch('owned', [{'role': 'assistant', 'content': 'after'}])
    assert [m['content'] for m in store.get_messages_as_conversation('owned')] == ['winner', 'after']
    assert store.failure is None and not store.journal['pending']
    # An explicit replay of a stale archive still reports the typed conflict to its caller.
    _archive_left_pending_then_overtaken(persistence, store, WorkerRPCRefused('busy'))
    with pytest.raises(WorkerHeldRowRewritten):
        store.retry_pending()
    assert store.failure is None and not store.journal['pending']
