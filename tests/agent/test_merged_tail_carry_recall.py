"""A summary merged into a carried tail row loaded by row id must still name that row as its original.

Row-addressed resume loads carry ``_row_id`` without a load snapshot, so after the merge only the pre-merge
payload proves the carry is a copy of the stored row; without it the original is archived beside the summary
and recall finds the same text twice.
"""

import pytest

from agent.context_compressor import ContextCompressor
from agent.conversation_compression_archive import commit_compaction, coverage_for_commit
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from tests.contracts.conftest import _BACKEND_FACTORIES, _SCOPES


@pytest.mark.parametrize("edited_after_load", [False, True])
@pytest.mark.parametrize("backend_name", sorted(_BACKEND_FACTORIES))
def test_merged_tail_carry_rewinds_its_row_and_recall_finds_it_once(backend_name, edited_after_load):
    if edited_after_load and backend_name != "sqlite":
        pytest.skip("in-place row edit is staged through the SQLite connection")
    with _BACKEND_FACTORIES[backend_name]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="s", source="cli"))
        for i, text in enumerate(("old question", "old answer", "uniquetailkey latest ask")):
            repo.append("s", NewMessage(role=("user", "assistant")[i % 2], content=text))
        held = [m.as_openai_message() for m in repo.read_resume_conversations("s").model]
        assert "_row_id" in held[-1] and "_db_row_snapshot" not in held[-1]
        mark = int(repo.active_watermark("s").last_active)
        carry = dict(held[-1])
        compressor = ContextCompressor("offline", config_context_length=100000, quiet_mode=True)
        compressor._merge_summary_into_tail_row(carry, "[CONTEXT COMPACTION] old work", "user", True)
        if edited_after_load:  # another surface shortens the carried row in place after this load (its text stays inside the carry)
            store.holder()._conn.execute("UPDATE messages SET content = ? WHERE id = ?",
                                         ("uniquetailkey latest", held[-1]["_row_id"]))
        covered, unresolved = coverage_for_commit(None, "s", held, persistence=store)
        commit_compaction(None, store, "s", [carry], watermark=mark, tail_count=1,
                          covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("s", TranscriptRead(view=TranscriptView.ALL)))
        if edited_after_load:  # the edit is not what the carry copied: it stays in recall, never rewound
            edited = next(r for r in rows if r.content == "uniquetailkey latest")
            assert edited.visibility.value != "rewound"
            return
        original = next(r for r in rows if r.content == "uniquetailkey latest ask")
        assert original.visibility.value == "rewound"
        assert len(store.search.search_messages("uniquetailkey", session_ids=["s"])) == 1


def test_worker_handoff_preserves_pre_merge_content():
    """Managed worker handoff rows must retain _pre_merge_content so the owner rewinds the original."""
    from agent.runtime_session_compression import _handoff_rows

    carry = {"role": "user", "content": "[CONTEXT COMPACTION] old\n\nask", "_pre_merge_content": "ask"}
    assert _handoff_rows([carry])[0].get("_pre_merge_content") == "ask"


@pytest.mark.parametrize("backend_name", sorted(_BACKEND_FACTORIES))
def test_snapshotless_timestamped_prompt_archived_on_compaction(backend_name):
    """A snapshot-less load (include_row_ids=False, repair_alternation=False) with a gateway timestamp
    prepended in memory still resolves its uid-named row during in-place compaction."""
    with _BACKEND_FACTORIES[backend_name]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="ts", source="cli"))
        repo.append("ts", NewMessage(role="user", content="summarize this prompt"))
        repo.append("ts", NewMessage(role="assistant", content="done"))
        held = [m.as_openai_message() for m in repo.read_conversation("ts")]
        assert "_db_row_snapshot" not in held[0] and "message_uid" in held[0]
        held[0]["content"] = "[Tue 2026-12-22 10:00:00 CET] " + held[0]["content"]
        mark = int(repo.active_watermark("ts").last_active)
        covered, unresolved = coverage_for_commit(None, "ts", held, persistence=store)
        commit_compaction(None, store, "ts", [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}],
                          watermark=mark, tail_count=0, covered_ids=covered, unresolved_held=unresolved)
        active = [r.content for r in repo.read_transcript("ts")]
        assert active == ["[CONTEXT COMPACTION] summary"]


def test_earlier_merged_pair_does_not_rewind_unrelated_answer_on_edited_tail():
    """An earlier alternation-merged user pair must not force positional tail rewind that hides an
    unrelated summarized answer when a carried tail row was edited after the load."""
    with _BACKEND_FACTORIES["sqlite"]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="m", source="cli"))
        for role, text in (
            ("user", "first prompt"),
            ("user", "second prompt"),
            ("assistant", "uniquemergeanswer alpha"),
            ("user", "question Q"),
            ("assistant", "answer B"),
        ):
            repo.append("m", NewMessage(role=role, content=text))
        held = [m.as_openai_message() for m in repo.read_conversation("m", ConversationRequest(repair_alternation=True))]
        mark = int(repo.active_watermark("m").last_active)
        # Another surface edits Q in place after the load.
        store.holder()._conn.execute(
            "UPDATE messages SET content = ? WHERE session_id = ? AND content = ?",
            ("question Q edited", "m", "question Q"),
        )
        covered, unresolved = coverage_for_commit(None, "m", held, persistence=store)
        replacement = [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, dict(held[-2]), dict(held[-1])]
        commit_compaction(None, store, "m", replacement, watermark=mark, tail_count=2,
                          covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("m", TranscriptRead(view=TranscriptView.ALL)))
        alpha = next(r for r in rows if r.content == "uniquemergeanswer alpha")
        assert alpha.visibility.value == "compaction_archived"
        assert len(store.search.search_messages("uniquemergeanswer", session_ids=["m"])) == 1
