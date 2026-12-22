"""A held dict's load-time row snapshot, not its text, says which stored row it is and whether it is stale.

A reload without row ids stamps each dict with the digest of the row it was read from. When the dict's
payload no longer equals its row, that digest tells a local re-render (gateway timestamps, a pruned tool
result: the row is unchanged, so it is summarized) from an edit after the load (the row changed: it stays
live). A dict without stored provenance (never persisted, no snapshot) names no row by equal text, and a
dict whose rows another compaction already summarized declines to publish over that compaction.
"""

import pytest

from agent.context_compressor import _fresh_compaction_message_copy
from agent.conversation_compression_archive import coverage_for_commit
from persistence.sqlite._state.errors import HeldRowRewrittenError
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    deactivate_messages_by_display_kind,
    get_active_message_watermark,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session


def _load(db, rows):
    create_session(db, "sid", source="test")
    for row in rows:
        append_message(db, "sid", **row)
    return get_messages_as_conversation(db, "sid", repair_alternation=True)  # the gateway and worker load


def _commit(db, store, held, replacement, tail_count, watermark=None):
    watermark = get_active_message_watermark(db, "sid") if watermark is None else watermark
    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    archive_and_compact(db, "sid", replacement, watermark=watermark, tail_count=tail_count,
                        covered_ids=covered, unresolved_held=unresolved)
    return get_messages(db, "sid")


CALL = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]


def _stamp_prompts(held):
    """Gateway replay prefixes user text with its timestamp; uid, marker and snapshot are unchanged."""
    return [{**m, "content": f"[Tue 2026-12-22 10:00] {m['content']}"} if m["role"] == "user" else m for m in held]


def _prune_tool_result(held):
    return [{**m, "content": "[tool result pruned]"} if m["role"] == "tool" else m for m in held]


RERENDERS = {
    "gateway_timestamps": ([
        {"role": "user", "content": "old prompt"}, {"role": "assistant", "content": "old reply"},
        {"role": "user", "content": "recent prompt"}, {"role": "assistant", "content": "recent reply"},
    ], _stamp_prompts),
    "pruned_tool_result": ([
        {"role": "user", "content": "read it"}, {"role": "assistant", "content": "", "tool_calls": CALL},
        {"role": "tool", "content": "file body", "tool_call_id": "call_1"},
        {"role": "assistant", "content": "done"},
    ], _prune_tool_result),
}


@pytest.mark.parametrize("case", list(RERENDERS))
def test_rerendered_dict_of_an_unchanged_row_summarizes_that_row(backend, scope_a, case):
    store = backend.open(scope_a)
    db = store.holder()
    rows, rerender = RERENDERS[case]
    held = rerender(_load(db, rows))
    live = _commit(db, store, held, [{"role": "user", "content": "S"}, _fresh_compaction_message_copy(held[-1])], 1)
    # Only the summary and the carried tail are live: no summarized prompt or half tool exchange survives.
    assert [row["content"] for row in live] == ["S", held[-1]["content"]]


def test_row_edited_after_the_load_stays_live(backend, scope_a):
    store = backend.open(scope_a)
    db = store.holder()
    held = _stamp_prompts(_load(db, RERENDERS["gateway_timestamps"][0]))
    db._conn.execute("UPDATE messages SET content = 'old prompt, edited' WHERE message_uid = ?", (held[0]["message_uid"],))
    db._conn.commit()
    live = _commit(db, store, held, [{"role": "user", "content": "S"}, _fresh_compaction_message_copy(held[-1])], 1)
    assert sorted(row["content"] for row in live) == ["S", "old prompt, edited", "recent reply"]


@pytest.mark.parametrize("edit", [False, True])
@pytest.mark.parametrize("uid", ["legacy", "duplicated"])
def test_snapshot_names_its_row_when_the_load_rewrote_its_text(backend, scope_a, uid, edit):
    """The load strips a padded prompt, so equal text finds only a later echo; the snapshot still names the row."""
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    for i, text in enumerate(["q", "a", " old ", "answer"]):
        row_id = append_message(db, "sid", ["user", "assistant"][i % 2], text, message_uid=f"u{i}")
        if i == 2:
            target = row_id
    if uid == "legacy":
        db._conn.execute("UPDATE messages SET message_uid = NULL WHERE id = ?", (target,))
        db._conn.commit()
    held = get_messages_as_conversation(db, "sid", repair_alternation=True)
    if edit:
        db._conn.execute("UPDATE messages SET content = 'edited' WHERE id = ?", (target,))
        db._conn.commit()
    append_message(db, "sid", "user", "old", message_uid="u2" if uid == "duplicated" else "echo")
    append_message(db, "sid", "assistant", "unseen", message_uid="extra")
    live = _commit(db, store, held, [{"role": "user", "content": "S"}, _fresh_compaction_message_copy(held[-1])], 1)
    # Rows the compactor never saw stay live, and so does an edit made after the load.
    assert [row["content"] for row in live] == ["S", "answer", *(["edited"] if edit else []), "old", "unseen"]


def test_compaction_over_history_another_compaction_summarized_declines(backend, scope_a):
    store = backend.open(scope_a)
    db = store.holder()
    rows = [{"role": role, "content": str(n)} for n, role in enumerate(["user", "assistant"] * 3)]
    worker_a = _load(db, rows)
    worker_b = get_messages_as_conversation(db, "sid", repair_alternation=True)
    _commit(db, store, worker_a, [{"role": "user", "content": "A"},
                                   *map(_fresh_compaction_message_copy, worker_a[-2:])], 2)
    with pytest.raises(HeldRowRewrittenError):
        _commit(db, store, worker_b, [{"role": "user", "content": "B"},
                                       *map(_fresh_compaction_message_copy, worker_b[-2:])], 2)
    assert [row["content"] for row in get_messages(db, "sid")] == ["A", "4", "5"]


def test_unresolved_model_switch_publishes_only_the_newer_pivot(backend, scope_a):
    store = backend.open(scope_a)
    db = store.holder()
    held = _load(db, [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}])
    marker = {"role": "user", "content": "old pivot", "display_kind": "model_switch"}  # this surface, never stamped
    append_message(db, "sid", "user", "new pivot", display_kind="model_switch")  # another surface switched since
    live = _commit(db, store, [*held, marker], [{"role": "user", "content": "S"}, marker], 1)
    # One pivot, the newer one, on the first attempt: refusing would restore the same history and fail every retry.
    assert [row["content"] for row in live] == ["S", "new pivot"]
    assert isinstance(marker.get("_row_id"), int)  # the carried copy is stored (inactive), so no flush re-inserts it


@pytest.mark.parametrize("switched", ["before_watermark", "during_summary"])
def test_a_row_addressed_pivot_on_the_watermark_path_yields_to_the_newer_switch(backend, scope_a, switched):
    store = backend.open(scope_a)
    db = store.holder()
    _load(db, [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"},
               {"role": "user", "content": "old pivot", "display_kind": "model_switch"}])
    held = get_messages_as_conversation(db, "sid", include_row_ids=True)
    watermark = get_active_message_watermark(db, "sid")
    deactivate_messages_by_display_kind(db, "sid", "model_switch")  # another surface switched since
    append_message(db, "sid", "user", "new pivot", display_kind="model_switch")
    # The held pivot's row is inactive, so coverage falls back to the watermark. Whether or not the watermark covers
    # the newer switch, it stays the one live pivot.
    live = _commit(db, store, held, [{"role": "user", "content": "S"}, _fresh_compaction_message_copy(held[-1])], 1,
                   watermark=None if switched == "before_watermark" else watermark)
    assert [(row["content"], row.get("display_kind")) for row in live] == [("S", None), ("new pivot", "model_switch")]


@pytest.mark.parametrize("stored_uid", ["fresh", "none", "null_stored"])
def test_unpersisted_repeat_never_claims_a_concurrent_row(backend, scope_a, stored_uid):
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    append_message(db, "sid", "user", "ok")
    append_message(db, "sid", "assistant", "A")
    held = get_messages_as_conversation(db, "sid", include_row_ids=True)
    concurrent = append_message(db, "sid", "user", "ok")  # another surface, below the lease watermark
    if stored_uid == "null_stored":
        db._conn.execute("UPDATE messages SET message_uid = NULL WHERE id = ?", (concurrent,))
        db._conn.commit()
    turn = {"role": "user", "content": "ok"}  # this turn's own prompt, never persisted
    if stored_uid != "none":
        turn["message_uid"] = "fresh-unstored-uid"
    live = _commit(db, store, [*held, turn], [{"role": "user", "content": "S"}, turn], 1)
    assert [row["content"] for row in live] == ["S", "ok", "ok"]
