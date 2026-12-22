"""Gateway timestamp replay re-renders stored user rows; compaction must still name them by their load version."""

from pathlib import Path

import pytest

from agent.conversation_compression_archive import coverage_for_commit
from gateway.run import _build_gateway_agent_history
from persistence.sqlite import SQLiteBackend
from persistence.sqlite.conversation._store.messages import (
    append_message, archive_and_compact, get_active_message_watermark, get_messages, get_messages_as_conversation)
from persistence.sqlite.conversation._store.sessions import create_session
from tests.contracts._scopes import profile_scope

TS = 1766400000.0


@pytest.mark.parametrize("edited_after_load", [False, True])
def test_timestamped_replay_rows_are_summarized_and_concurrent_edits_stay_live(tmp_path: Path, edited_after_load):
    scope = profile_scope("a")
    backend = SQLiteBackend({scope.hermes_home_key: tmp_path / "s.db"})
    try:
        store = backend.open(scope)
        db = store.holder()
        create_session(db, "s", source="test")
        for role, text in (("user", "Q"), ("assistant", "A"), ("user", "again"), ("assistant", "repeat")):
            append_message(db, "s", role, text)
        stored = get_messages_as_conversation(db, "s", repair_alternation=True)  # load_transcript's read
        for message in stored:
            message.setdefault("timestamp", TS)
        held, _ = _build_gateway_agent_history(stored, inject_timestamps=True)
        assert held[0]["content"] != "Q"  # the replay re-rendered the prompt
        watermark = get_active_message_watermark(db, "s")
        if edited_after_load:  # another surface edits the first prompt in place after this load
            row_id = get_messages(db, "s")[0]["id"]
            db._conn.execute("UPDATE messages SET content = ? WHERE id = ?", ("Q edited", row_id))
        covered, unresolved = coverage_for_commit(db, "s", held, persistence=store)
        archive_and_compact(db, "s", [dict(role="user", content="S"), dict(held[-1])], watermark=watermark,
                            tail_count=1, covered_ids=covered, unresolved_held=unresolved)
        live = [m["content"] for m in get_messages(db, "s")]
        # Summarized rows leave active history; a row edited after the load keeps its edit live.
        assert ("Q" in live, "again" in live) == (False, False)
        assert ("Q edited" in live) is edited_after_load
    finally:
        backend.close()
