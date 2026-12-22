"""A summary merged into a carried tail row loaded by row id must still name that row as its original.

Row-addressed resume loads carry ``_row_id`` without a load snapshot, so after the merge only the pre-merge
payload proves the carry is a copy of the stored row; without it the original is archived beside the summary
and recall finds the same text twice.
"""

import pytest

from agent.context_compressor import ContextCompressor
from agent.conversation_compression_archive import commit_compaction, coverage_for_commit
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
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
