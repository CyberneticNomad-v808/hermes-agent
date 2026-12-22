"""Held dicts with repeated text still name their own rows, so an in-place commit keeps concurrent writes.

A gateway reload carries no ``_row_id``. When the held text occurs more than once (the user really
said it twice, or another surface appended an equal exchange after the load), the text alone cannot
say which row a dict is. Falling back to the lease watermark then archives the rows another surface
wrote after the load. The dict's ``message_uid`` may pick among the rows whose text equals it, never
a row whose stored text or role differs: such a dict is stale and keeps the watermark.
"""

from collections import Counter

import pytest

from agent.context_compressor import _DB_PERSISTED_MARKER, _fresh_compaction_message_copy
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
    # Recall (live plus summarized history) holds each message once: the tail's originals are rewound
    # behind their copies, and no summarized row was rewound out of recall in place of a tail original.
    recalled = Counter(tuple(row) for row in db._conn.execute(
        "SELECT role, content FROM messages WHERE session_id = 'sid' AND (active = 1 OR compacted = 1)").fetchall())
    assert recalled == Counter([("user", SUMMARY), *[(m["role"], m["content"]) for m in held], *echo])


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
    # The changed row is never claimed, and its dict names no other row in its place (the earlier
    # "same" is its own dict's). The other held rows stay named exactly: abandoning the proof to the
    # watermark would archive rows another surface wrote after the load.
    assert proved is not None and row_id not in proved[0]


def _absorbed_tail(held, rewritten=False):
    """``/compress here 1``: the kept tail is a marker-less copy whose row id moved into its absorbed ids."""
    tail = _fresh_compaction_message_copy(held[-1])
    tail["_absorbed_row_ids"] = [tail.pop("_row_id")]
    if rewritten:
        tail["content"] = "answer, re-rendered"
    return [*held[:-1], tail]


def _legacy_first(db, held):
    """A pre-uid row (backfill not done) whose dict comes before a later, uid-bearing copy of its text."""
    db._conn.execute("UPDATE messages SET message_uid = NULL WHERE message_uid = ?", (held[2]["message_uid"],))
    db._conn.commit()
    held[2].pop("message_uid")
    return held


def _rewritten_after_load(db, held):
    """Another surface edits a summarized prompt after the load; no other row holds its text."""
    db._conn.execute("UPDATE messages SET content = 'ok, edited' WHERE message_uid = ?", (held[2]["message_uid"],))
    db._conn.commit()
    return held


STORE_CHANGES = {"legacy_repeat_first": _legacy_first, "rewritten_after_load": _rewritten_after_load}


IMAGE = [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]
# case -> (rows loaded with ids, rows loaded without ids, held-list transform, extra held dict)
IDENTITY_CASES = {
    # A fresh-uid unpersisted repeat of a covered prompt names no stored row: not the covered one, not an append.
    "fresh_uid_repeat": ([("user", "ok"), ("assistant", "A")], [], None, {"role": "user", "content": "ok"}),
    "fresh_uid_repeat_marked": ([("user", "ok"), ("assistant", "A")], [], None,
                                {"role": "user", "content": "ok", _DB_PERSISTED_MARKER: True}),
    # A duplicate copy of a held dict names the same row its first copy did.
    "duplicate_copy": ([], [("user", "Q"), ("assistant", "A"), ("user", "ok"), ("assistant", "answer")],
                       lambda held: [*held[:3], dict(held[2]), *held[3:]], None),
    "absorbed_tail": ([("user", "Q"), ("assistant", "A"), ("user", "ok"), ("assistant", "answer")], [],
                      _absorbed_tail, None),
    "absorbed_tail_rewritten": ([("user", "Q"), ("assistant", "A"), ("user", "ok"), ("assistant", "answer")], [],
                                lambda held: _absorbed_tail(held, rewritten=True), None),
    # A gateway reload keeps a multimodal user turn in the tail; its uid names its unchanged row.
    "multimodal_tail": ([], [("user", "Q"), ("assistant", "A"), ("user", IMAGE), ("assistant", "answer")],
                        lambda held: [*held[:2], *map(_fresh_compaction_message_copy, held[2:])], None),
    "legacy_repeat_first": ([], [("user", "Q"), ("assistant", "A"), ("user", "again"), ("assistant", "x"),
                                 ("user", "again"), ("assistant", "y")], None, None),
    # Its uid still names the edited row: the dict names nothing, and the edit stays live.
    "rewritten_after_load": ([], [("user", "Q"), ("assistant", "A"), ("user", "ok"), ("assistant", "answer")],
                             None, None),
}


@pytest.mark.parametrize("late", [False, True], ids=["before_lease", "after_lease"])
@pytest.mark.parametrize("case", list(IDENTITY_CASES))
def test_held_identity_keeps_concurrent_rows(backend, scope_a, case, late):
    """Each held dict names its own row or none; a row another surface wrote after the load is never one of them."""
    with_ids, without_ids, transform, extra = IDENTITY_CASES[case]
    store = backend.open(scope_a)
    db = store.holder()
    create_session(db, "sid", source="test")
    for role, content in [*with_ids, *without_ids]:
        append_message(db, "sid", role, content)
    held = [*get_messages_as_conversation(db, "sid", include_row_ids=True)[:len(with_ids)],
            *get_messages_as_conversation(db, "sid", include_row_ids=False)[len(with_ids):]]
    if case in STORE_CHANGES:
        held = STORE_CHANGES[case](db, held)
    held = transform(held) if transform else held
    if extra:
        held.append({**extra, "message_uid": "fresh-unstored-uid"})
    if not late:
        append_message(db, "sid", "user", "ok")
    watermark = get_active_message_watermark(db, "sid")
    if late:
        append_message(db, "sid", "user", "ok")
    concurrent = db._conn.execute("SELECT message_uid FROM messages WHERE session_id = 'sid' ORDER BY id DESC").fetchone()[0]

    covered, unresolved = coverage_for_commit(db, "sid", held, persistence=store)
    assert _proved_coverage(db, db._conn, "sid", covered, unresolved, watermark) is not None
    archive_and_compact(db, "sid", [{"role": "user", "content": SUMMARY}, held[-1]], watermark=watermark,
                        tail_count=1, covered_ids=covered, unresolved_held=unresolved)
    live = {row["message_uid"]: row["content"] for row in get_messages(db, "sid")}
    assert live.get(concurrent) == "ok"
    if case == "rewritten_after_load":
        assert live.get(held[2]["message_uid"]) == "ok, edited"
