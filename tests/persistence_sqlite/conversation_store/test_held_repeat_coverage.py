"""Held dicts with repeated text still name their own rows, so an in-place commit keeps concurrent writes.

A gateway reload carries no ``_row_id``. When the held text occurs more than once (the user really
said it twice, or another surface appended an equal exchange after the load), the text alone cannot
say which row a dict is. Falling back to the lease watermark then archives the rows another surface
wrote after the load. The dict's ``message_uid`` may pick among the rows whose text equals it, never
a row whose stored text or role differs: such a dict is stale and keeps the watermark.
"""

import pytest

from agent.conversation_compression_archive import coverage_for_commit
from persistence.sqlite.conversation._store.coverage import _proved_coverage
from persistence.sqlite.conversation._store.messages import (
    append_message,
    archive_and_compact,
    get_active_message_watermark,
    get_messages,
    get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session

SUMMARY = "summary of the held rows"
PAIR = [("user", "again"), ("assistant", "same")]


def _seed(db, head, held_rows):
    create_session(db, "sid", source="test")
    for role, content in head:
        append_message(db, "sid", role, content)
    held = get_messages_as_conversation(db, "sid", include_row_ids=True)
    for role, content in held_rows:
        append_message(db, "sid", role, content)
    held.extend(get_messages_as_conversation(db, "sid", include_row_ids=False)[len(head):])
    return held


# case -> (rows held with ids, rows held without ids, rows another surface appends before the lease)
CASES = {
    # The user really said it twice; another surface appends the same exchange a third time.
    "true_repeat_keeps_the_echo": ([("user", "U1"), ("assistant", "A1")], [*PAIR, *PAIR], PAIR),
    # Both copies are summarized: two held dicts must name two rows, not the first copy twice.
    "summarized_repeat_names_each_copy": ([("user", "U1"), ("assistant", "A1")],
                                          [*PAIR, *PAIR, ("user", "U3"), ("assistant", "A3")], PAIR),
    # An older identical row is already named by its id: the first text match is that row, not the held one.
    "older_identical_row_is_not_the_held_one": ([("user", "U1"), *PAIR],
                                                [("user", "U2"), *PAIR, ("user", "U3"), ("assistant", "A3")], PAIR),
    # The same text under both roles must not let one role's dict claim the other's row.
    "equal_text_across_roles": ([("user", "U1"), ("assistant", "A1")],
                                [("user", "same"), ("assistant", "same")] * 2, [("user", "same"), ("assistant", "same")]),
}


@pytest.mark.parametrize("case", list(CASES))
def test_repeated_held_text_keeps_rows_written_after_the_load(backend, scope_a, case):
    head, unnamed, echo = CASES[case]
    store = backend.open(scope_a)
    db = store.holder()
    held = _seed(db, head, unnamed)
    for role, content in echo:  # after the handler read the chat, before the lease
        append_message(db, "sid", role, content)
    watermark = get_active_message_watermark(db, "sid")

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    archive_and_compact(db, "sid", [{"role": "user", "content": SUMMARY}, *held[-2:]],
                        watermark=watermark, tail_count=2, covered_ids=covered, unresolved_held=unresolved)

    live = [(row["role"], row["content"]) for row in get_messages(db, "sid")]
    assert live == [("user", SUMMARY), *[(m["role"], m["content"]) for m in held[-2:]], *echo]
    recalled = [row[0] for row in db._conn.execute(
        "SELECT id FROM messages WHERE session_id = 'sid' AND (active = 1 OR compacted = 1)").fetchall()]
    assert len(recalled) == len(set(recalled))


@pytest.mark.parametrize("stale", ["rewritten", "other_role", "archived"])
def test_uid_never_proves_a_row_whose_text_or_role_differs(backend, scope_a, stale):
    store = backend.open(scope_a)
    db = store.holder()
    held = _seed(db, [("user", "U1"), ("assistant", "A1")], [*PAIR, *PAIR])
    conn = db._conn
    target = held[-1]  # the second "same": its uid names the newest assistant row
    row_id = conn.execute("SELECT id FROM messages WHERE message_uid = ?", (target["message_uid"],)).fetchone()[0]
    if stale == "rewritten":
        conn.execute("UPDATE messages SET content = 'edited elsewhere' WHERE id = ?", (row_id,))
    elif stale == "other_role":
        conn.execute("UPDATE messages SET role = 'user' WHERE id = ?", (row_id,))
    else:
        conn.execute("UPDATE messages SET active = 0 WHERE id = ?", (row_id,))
    conn.commit()

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    proved = _proved_coverage(db, conn, "sid", covered, unresolved, get_active_message_watermark(db, "sid"))
    # The changed row is never claimed; with only the earlier "same" left the text is ambiguous no more,
    # but two held dicts cannot both be that one row, so the proof is abandoned to the watermark.
    assert proved is None or row_id not in proved[0]
    assert proved is None
