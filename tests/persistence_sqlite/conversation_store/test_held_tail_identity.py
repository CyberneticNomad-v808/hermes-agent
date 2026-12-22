"""A carried tail rewinds only the rows its own dicts name, never the next-newest summarized row.

The tail's originals are rewound behind their verbatim copies so recall holds each message once.
When a tail dict names no summarized row (its row was edited after the load, so it stays live), a
count of the newest summarized rows would rewind an unrelated older message out of recall instead.
"""

import pytest

from agent.context_compressor import _fresh_compaction_message_copy
from agent.conversation_compression_archive import coverage_for_commit
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_active_message_watermark,
    get_messages_as_conversation,
    set_user_message_content,
)
from persistence.sqlite.conversation._store.sessions import create_session

ROWS = [("user", "Q"), ("assistant", "A"), ("user", "old"), ("assistant", "answer")]


def _recall(db):
    return [row[0] for row in db._conn.execute(
        "SELECT content FROM messages WHERE session_id = 'sid' AND (active = 1 OR compacted = 1) ORDER BY id")]


@pytest.mark.parametrize("named", [0, 2, 4], ids=["id_less", "first_pair_named", "all_named"])
def test_tail_rewinds_only_rows_its_dicts_name(backend, scope_a, named):
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    ids = [append_message(db, "sid", role, content) for role, content in ROWS]
    held = [*get_messages_as_conversation(db, "sid", include_row_ids=True)[:named],
            *get_messages_as_conversation(db, "sid", include_row_ids=False)[named:]]
    assert set_user_message_content(db, "sid", ids[2], "edited") == 1  # after the load
    watermark = get_active_message_watermark(db, "sid")

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    tail = [_fresh_compaction_message_copy(m) for m in held[-2:]]
    archive_and_compact(db, "sid", [{"role": "user", "content": "S"}, *tail], watermark=watermark,
                        tail_count=2, covered_ids=covered, unresolved_held=unresolved)

    recall = _recall(db)
    # Q and A were summarized, never carried: both stay recallable, and so does the edit.
    assert recall.count("Q") == 1 and recall.count("A") == 1
    assert "edited" in recall
    assert recall.count("answer") == 1


@pytest.mark.parametrize("rewrite", [
    pytest.param(lambda text: f"[Tue 2026-12-22 10:00] {text}", id="gateway_timestamp"),
    pytest.param(lambda text: f"[Summary of earlier turns]\n\n{text}", id="summary_merged_in"),
])
def test_a_rewritten_tail_copy_rewinds_its_unchanged_row(backend, scope_a, rewrite):
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    for role, content in ROWS:
        append_message(db, "sid", role, content)
    held = get_messages_as_conversation(db, "sid", repair_alternation=True)  # snapshot-stamped, as the gateway loads
    held[2] = {**held[2], "content": rewrite(held[2]["content"])}  # an in-memory re-render; the row is unchanged
    watermark = get_active_message_watermark(db, "sid")

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    tail = [_fresh_compaction_message_copy(m) for m in held[-2:]]
    archive_and_compact(db, "sid", [{"role": "user", "content": "S"}, *tail], watermark=watermark,
                        tail_count=2, covered_ids=covered, unresolved_held=unresolved)

    # The live copy stands for the row: its original is rewound, not left in recall beside it.
    copies = db._conn.execute("SELECT active, compacted FROM messages WHERE message_uid = ? ORDER BY id",
                              (held[2]["message_uid"],)).fetchall()
    assert sorted(tuple(row) for row in copies) == [(0, 0), (1, 0)]
