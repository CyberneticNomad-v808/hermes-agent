"""Carried-row coverage proofs for compaction."""


from __future__ import annotations
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, Optional
from session_rules.turns import (
    _DB_PERSISTED_MARKER, MERGED_DURABLE_ROWS, MESSAGE_UID, OWN_ROW, RETIRED_DURABLE_ROWS, RETIRED_ROW,
    UNNAMED_DURABLE_ROWS, message_uid_or_none,
)
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    _decode_content, _decode_display_metadata, _encode_content, _loaded_view_content, _row_identity, _serialized_message_row,
)
from persistence.sqlite.conversation._store.messages_sql import _parse_tool_calls
from persistence.sqlite.conversation._store.rules import ABSORBED_ROW_IDS, DB_ROW_SNAPSHOT, PRE_MERGE_CONTENT, strip_leading_message_timestamps


@dataclass(frozen=True, slots=True)
class _CoverageTail:
    """Proved repair provenance carried from ``_proved_coverage`` into ``_tail_originals``."""

    merged_away: frozenset[int] = frozenset()
    groups: tuple[tuple[tuple[Any, ...], tuple[int, ...]], ...] = ()


def _merged_width(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 2 else 0


def _adjacent_user_runs(seq: list[tuple[int, str, Any]], content: str, width: int) -> list[list[int]]:
    runs: list[list[int]] = []
    for start in range(len(seq)):
        merged = ""
        for end in range(start, len(seq)):
            _rid, role, part = seq[end]
            if role != "user" or not isinstance(part, str):
                break
            merged = f"{merged}\n\n{part}" if merged and part else (merged or part)
            if not content.startswith(merged):
                break
            if end - start + 1 == width:
                if merged == content:
                    runs.append([seq[i][0] for i in range(start, end + 1)])
                break
    return runs


def _tail_keys(message: dict[str, Any]) -> tuple[tuple[Any, ...], ...]:
    role = message.get("role", "unknown")
    tcid = message.get("tool_call_id")
    tcs = _parse_tool_calls(message.get("tool_calls"))
    candidates = [message.get("content")]
    if message.get(PRE_MERGE_CONTENT) is not None:
        candidates.append(message[PRE_MERGE_CONTENT])
    keys: list[tuple[Any, ...]] = []
    for raw in candidates:
        keys.append(_row_identity(role, raw, tcid, tcs))
        if isinstance(raw, str):
            stripped, _ = strip_leading_message_timestamps(raw)
            if stripped != raw:
                keys.append(_row_identity(role, stripped, tcid, tcs))
    return tuple(dict.fromkeys(keys))


def _text_of(content: Any) -> str:
    """The text a message carries: a string, or its text parts joined; image parts carry none."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "") for part in content
            if isinstance(part, dict) and part.get("type") in {"text", "input_text", "output_text"})
    return ""


def _holds_as_block(inner: str, outer: str) -> bool:
    """True when *inner* sits in *outer* as whole lines: the compressor adds only whole blocks around a carried
    row's text (header, markers, summary), so a hit that starts or ends mid-line is the row losing text instead.
    Blanks beside the hit count as line edges: the load lens strips the stored text, never the copy inside."""
    start = outer.find(inner)
    while start != -1:
        end = start + len(inner)
        if not outer[:start].rpartition("\n")[2].strip() and not outer[end:].partition("\n")[0].strip():
            return True
        start = outer.find(inner, start + 1)
    return False


def _images_replaced(stored: Any, held: Any) -> bool:
    """True when *held* is *stored* with at least one image part swapped for a text part, all else equal."""
    from persistence.sqlite.conversation._store.rules import _is_image_part

    if not (isinstance(stored, list) and isinstance(held, list)) or len(stored) != len(held):
        return False
    swapped = False
    for was, now in zip(stored, held):
        if was == now:
            continue
        if not (_is_image_part(was) and isinstance(now, dict) and now.get("type") == "text"):
            return False
        swapped = True
    return swapped


def _carried_tail_ids(
    holder: StoreHolder, conn, tail_ids: list[int], compacted_messages: list[dict[str, Any]],
) -> tuple[dict[int, int], set[int]]:
    """Rows of *tail_ids* that *compacted_messages* already carry -> ``({row id: carrying dict index}, weak)``.

    A row above the watermark is normally a concurrent append the summary never saw, so the commit
    clones it after the compacted set. A row the compressor ALSO held (flushed after the watermark
    was read, or left unnamed so coverage fell back to the watermark) is already in the compacted
    set as a carried copy; cloning it too stores the message twice, with a fresh id and timestamp
    each (#137197). A claim must prove the occurrence AND the version, so the next request sees exactly
    what it would have seen with the clone minus the second copy: only a dict that names the row
    (``_row_id``, else ``message_uid``) may claim it, never matching text, which another surface can
    append independently. The first pass claims a named dict holding the row's stored content and its
    replayed sidecars (``_same_version``). The second lets a still-unclaimed named dict with other content
    claim the row only when the compressor's own rewrite of the row's CURRENT version explains the
    difference (see ``_rewrite_explains``), exactly one tail row carries that uid and no active row
    outside *tail_ids* does (there the dict's original is that row, so the tail row is another version).
    Anything else is cloned: a duplicate, never a stale or missing model input. Each dict claims at most
    one row and each row is claimed once.

    ``weak`` holds the rows claimed by a rewritten carry: it is not the stored text, so the caller archives
    those as compacted history, never rewinds them out of display.
    """
    if not tail_ids or not compacted_messages:
        return {}, set()
    by_row, by_uid = _index_held_dicts(holder, compacted_messages)
    rows = conn.execute(
        # Every column: the claims compare replayed sidecars and the row's version digest (DB_ROW_SNAPSHOT).
        f"SELECT * FROM messages WHERE id IN ({_placeholders(tail_ids)}) ORDER BY id", tail_ids,
    ).fetchall()
    active_named = _active_named_row_ids(conn, rows[0]["session_id"], by_row) if (by_row and rows) else set()
    carried: dict[int, int] = {}
    for row in rows:
        index = _claim_stored_copy(holder, row, compacted_messages, by_row, by_uid, set(carried.values()), active_named)
        if index is not None:
            carried[int(row["id"])] = index
    named_uids = {*by_uid, *(named[2] for named in by_row.values() if named[2] is not None)}
    held_elsewhere = _uids_active_outside(conn, rows, tail_ids, named_uids)
    tail_uids = Counter(row[MESSAGE_UID] for row in rows if row[MESSAGE_UID])
    weak: set[int] = set()
    for row in rows:
        row_id, row_uid = int(row["id"]), row[MESSAGE_UID] or None
        if row_id in carried or row_uid is None or tail_uids[row_uid] != 1 or row_uid in held_elsewhere:
            continue
        index = _rewritten_carry(
            holder, row, row_uid, compacted_messages, by_row, by_uid, set(carried.values()), active_named)
        if index is not None:
            carried[row_id] = index
            weak.add(row_id)
    return carried, weak


def _active_named_row_ids(conn, session_id: str, by_row: dict[int, Any]) -> set[int]:
    """Row ids named by held dicts that are STILL active in *session_id*.

    A held dict whose ``_row_id`` still names an active row owns that row and must not steal a
    *different* active row via ``by_uid``; once its ``_row_id`` is gone (e.g. a concurrent
    ``replace_messages(active_only=True)`` re-issued row ids), ``by_uid`` fallback applies.
    """
    named_ids = sorted(by_row)
    if not named_ids:
        return set()
    return {
        int(found["id"])
        for chunk in _id_chunks(named_ids)
        for found in conn.execute(
            f"SELECT id FROM messages WHERE session_id = ? AND active = 1 AND id IN ({_placeholders(chunk)})",
            (session_id, *chunk),
        ).fetchall()
    }


def _index_held_dicts(holder: StoreHolder, compacted_messages: list[dict[str, Any]]) -> tuple[dict, dict]:
    """Held dicts by the name they carry: ``_row_id`` -> (index, identity, uid); uid -> [(index, identity, row_id)].
    A dict naming neither is never a claim: equal text is not the same occurrence."""
    by_row: dict[int, tuple[int, tuple[Any, ...], Optional[str]]] = {}
    by_uid: dict[str, list[tuple[int, tuple[Any, ...], Optional[int]]]] = {}
    for index, message in enumerate(compacted_messages):
        if not isinstance(message, dict):
            continue
        identity = _row_identity(
            message.get("role", "unknown"), message.get("content"), message.get("tool_call_id"),
            _parse_tool_calls(message.get("tool_calls")))
        raw_row_id = message.get("_row_id")
        row_id = raw_row_id if isinstance(raw_row_id, int) and not isinstance(raw_row_id, bool) and raw_row_id > 0 else None
        uid = message_uid_or_none(message)
        if row_id is not None:
            # Authoritative only while the stored identity still matches (a stale stamp names another row).
            by_row.setdefault(row_id, (index, identity, uid))
        if uid is not None:
            by_uid.setdefault(uid, []).append((index, identity, row_id))
    return by_row, by_uid


def _claim_stored_copy(
    holder: StoreHolder, row, compacted_messages, by_row, by_uid, claimed, active_named: Collection[int] = frozenset(),
) -> Optional[int]:
    """First pass: the unclaimed dict naming *row* (``_row_id``, else uid) that replays exactly as it does."""
    identity = _row_identity(
        row["role"], _decode_content(row["content"]), row["tool_call_id"], _parse_tool_calls(row["tool_calls"]))
    named = by_row.get(int(row["id"]))
    candidates = [named[0]] if named and named[1] == identity and named[2] and named[2] == row[MESSAGE_UID] else []
    row_uid = row[MESSAGE_UID] or None
    if row_uid:
        candidates += [
            index for index, held, held_row_id in by_uid.get(row_uid, ())
            if held == identity and (held_row_id is None or held_row_id not in active_named)
        ]
    return next((index for index in candidates
                 if index not in claimed and _same_version(holder, row, compacted_messages[index])), None)


def _rewritten_carry(
    holder: StoreHolder, row, row_uid, compacted_messages, by_row, by_uid, claimed, active_named: Collection[int] = frozenset(),
) -> Optional[int]:
    """Second pass: the one unclaimed dict naming *row* (``_row_id`` with the row's uid, else its uid alone)
    whose different content the compressor's rewrite of that row explains; None means clone."""
    named = by_row.get(int(row["id"]))
    if named is not None and named[2] == row_uid:
        candidates = [named[0]]
    else:
        candidates = [
            index for index, _identity, held_row_id in by_uid.get(row_uid, ())
            if held_row_id is None or held_row_id not in active_named
        ]
    candidates = [index for index in candidates if index not in claimed]
    if len(candidates) != 1:
        return None
    if _rewrite_explains(holder, row, compacted_messages[candidates[0]]):
        return candidates[0]
    return None


def _copy_of_current_row(row, held: dict[str, Any]) -> bool:
    """Whether *held* was copied from *row*'s current version, so extra text in it is the compressor's.

    Containment alone cannot tell "the compressor added text" from "the row lost text after the copy"
    (an in-place edit that shortens it). Only the stored-row digest a flushed dict carries settles it: a
    mismatch means the row was rewritten after the copy. A copy without one (a bare uid copy, or a
    row-addressed load, which omits the digest by design) may predate any number of rewrites, so the row
    is cloned: a duplicate, never an older instruction in place of the current one."""
    # Runtime import avoids the transcript_repair -> hermes_state_messages module cycle.
    from persistence.sqlite.conversation._store.transcript_repair import transcript_row_snapshot

    snapshot = held.get(DB_ROW_SNAPSHOT)
    return isinstance(snapshot, str) and snapshot == transcript_row_snapshot(row)


def _rewrite_explains(holder: StoreHolder, row, held: dict[str, Any]) -> bool:
    """True when *held* differs from stored *row* only the way the compressor rewrites a carry it keeps:
    image parts replaced by text placeholders, or, for a copy of the row's current version, the row's
    text kept verbatim as whole lines inside a longer text (a summary merged in, prior-context header and
    markers around it); and its sidecars still replay the row's. The summary flag alone is not enough: a
    flagged copy taken before an in-place rewrite of the row would put the older text back."""
    role = row["role"]
    if (held.get("role"), held.get("tool_call_id") or None) != (role, row["tool_call_id"] or None):
        return False
    if (_parse_tool_calls(held.get("tool_calls")) or None) != (_parse_tool_calls(row["tool_calls"]) or None):
        return False
    stored = _loaded_view_content(role, _decode_content(row["content"]))
    content = _loaded_view_content(role, held.get("content"))
    if not _same_version(holder, row, held):
        return False
    if _images_replaced(stored, content):
        return True
    if not _copy_of_current_row(row, held):
        return False
    stored_text = _text_of(stored)
    return bool(stored_text.strip()) and _holds_as_block(stored_text, _text_of(content))


def _uids_active_outside(conn, rows, tail_ids: list[int], named_uids) -> set[str]:
    """uids of tail *rows* a held dict names that an ACTIVE row outside *tail_ids* (a covered row, below the
    watermark) also carries: there the dict's own original is that row, so the tail row is another version."""
    wanted = sorted({row[MESSAGE_UID] for row in rows if row[MESSAGE_UID] in named_uids})
    if not wanted:
        return set()
    tail, session_id = set(tail_ids), rows[0]["session_id"]
    return {
        found[MESSAGE_UID]
        for chunk in _id_chunks(wanted)
        for found in conn.execute(
            f"SELECT id, {MESSAGE_UID} FROM messages WHERE session_id = ? AND active = 1 "
            f"AND {MESSAGE_UID} IN ({_placeholders(chunk)})", (session_id, *chunk)).fetchall()
        if int(found["id"]) not in tail
    }


def refuse_stale_replacements(holder: StoreHolder, conn, session_id: str, held: list[Any]) -> dict[int, int]:
    """Abort the commit when a held dict's row was replaced by another write the compactor never saw.

    A message is its ``message_uid``. When the row a held dict names (``_row_id``) is no longer active but an
    active row with the same uid is (a concurrent ``replace_messages`` re-issued it), the commit may stand
    that row in for the dict only if it replays and displays the same: content, tool fields, ``display_kind``
    and the replay sidecars (``api_content``, reasoning). Otherwise the newer write wins: the commit raises
    :class:`HeldRowRewrittenError` (the caller keeps its history and retries), never republishing the
    older text over it (#155151)."""
    named: dict[int, dict[str, Any]] = {}
    for message in held:
        if not isinstance(message, dict):
            continue
        row_id = message.get("_row_id")
        if isinstance(row_id, int) and not isinstance(row_id, bool) and row_id > 0:
            named.setdefault(row_id, message)
    if not named:
        return {}
    alive = _active_named_row_ids(conn, session_id, named)
    gone: dict[str, list[dict[str, Any]]] = {}
    for row_id, message in named.items():
        if row_id not in alive and (uid := message_uid_or_none(message)):
            gone.setdefault(uid, []).append(message)
    if not gone:
        return {}
    replacements = {}
    for chunk in _id_chunks(sorted(gone)):
        for row in conn.execute(f"SELECT * FROM messages WHERE session_id = ? AND active = 1 "
                                f"AND {MESSAGE_UID} IN ({_placeholders(chunk)}) ORDER BY id", (session_id, *chunk)).fetchall():
            if row["id"] in alive:
                continue
            pending = gone[row[MESSAGE_UID]]
            for index, message in enumerate(pending):
                if _same_payload(row, message) and _same_version(holder, row, message):
                    replacements[pending.pop(index)["_row_id"]] = row["id"]
                    break
            else:
                from persistence.sqlite._state.errors import HeldRowRewrittenError
                raise HeldRowRewrittenError(
                    f"a held message of session {session_id} was replaced by a newer write before the commit")
    return replacements


def _same_version(holder: StoreHolder, row, held: dict[str, Any]) -> bool:
    """Check both directions: an absent sidecar must not erase one written in the meantime."""
    from persistence.sqlite.conversation._store.transcript_repair import REPLAY_SIDECARS
    serialized = _serialized_message_row(holder, row["session_id"], held, float(row["timestamp"] or 0))
    return (message_uid_or_none(held) == row[MESSAGE_UID]
            and (row["tool_name"] or None) == (held.get("tool_name") or None)
            and (row["display_kind"] or None) == (held.get("display_kind") or None)
            and _decode_display_metadata(serialized["display_metadata"]) == _decode_display_metadata(row["display_metadata"])
            and all(serialized[col] == row[col] for col in ("api_content", *REPLAY_SIDECARS)))


def _carried_tail_slots(carried: dict[int, int], compacted_count: int, tail_count: int) -> int:
    """How many of the carried tail's *tail_count* dicts name a row in *carried*: those originals sit
    above the watermark, so the positional rewind below it must take that many fewer rows."""
    if tail_count <= 0:
        return 0
    return sum(1 for index in carried.values() if index >= compacted_count - int(tail_count))


def _resolve_carried_row_ids(
    holder: StoreHolder, conn, session_id: str, carried_messages: list[dict[str, Any]], replacements: list[dict[str, Any]],
) -> list[int]:
    """Rewind unchanged carries. A HeldMessage names a UID but omits replay fields;
    compare the full replacement, not its lossy coverage record, against the stored version.
    """
    by_uid: dict[str, list[dict[str, Any]]] = {}
    for msg in replacements:
        if uid := message_uid_or_none(msg):
            by_uid.setdefault(uid, []).append(msg)
    named: dict[str, list[tuple[Any, dict[str, Any]]]] = {}
    resolved = []
    for held in carried_messages:
        uid = message_uid_or_none(held)
        if not uid:
            if (legacy := _legacy_coverage_id(conn, session_id, held)) is not None:
                resolved.append(legacy)
            continue
        candidates = by_uid.get(uid, [])
        rid = held.get("_row_id")
        full = next((m for m in candidates if rid is not None and m.get("_row_id") == rid), None)
        if full is None and len(candidates) == 1:
            full = candidates[0]
        named.setdefault(uid, []).append((rid, full or held))
    for chunk in _id_chunks(sorted(named)):
        rows = conn.execute(
            f"SELECT * FROM messages WHERE session_id = ? AND active = 1 "
            f"AND message_uid IN ({_placeholders(chunk)})", (session_id, *chunk)).fetchall()
        counts = Counter(row[MESSAGE_UID] for row in rows)
        for row in rows:
            uid = row[MESSAGE_UID]
            if any((counts[uid] == 1 or rid == row["id"]) and _same_payload(row, msg) and _same_version(holder, row, msg)
                   for rid, msg in named[uid]):
                resolved.append(int(row["id"]))
    return resolved


def _legacy_coverage_id(conn, session_id: str, held: dict[str, Any]) -> Optional[int]:
    """Pre-UID coverage records only name physical rewind targets, never timestamp
    donors or race claims. Validate a row id or a unique stored clock tick; never
    search for a row by text. Ambiguous ticks cannot identify a rewind target.
    """
    sql = "SELECT * FROM messages WHERE session_id = ? AND active = 1 AND "
    for field, value in (("id", held.get("_row_id")), ("timestamp", held.get("timestamp"))):
        if value is not None:
            rows = conn.execute(sql + field + " = ? LIMIT 2", (session_id, value)).fetchall()
            if len(rows) == 1 and _same_payload(rows[0], held):
                return int(rows[0]["id"])
    return None


def _same_payload(row, message):
    return (_row_identity(row["role"], _decode_content(row["content"]), row["tool_call_id"],
                          _parse_tool_calls(row["tool_calls"]))
            == _row_identity(message.get("role", "unknown"), message.get("content"), message.get("tool_call_id"),
                             _parse_tool_calls(message.get("tool_calls"))))


def _same_content_or_timestamp_stripped(row, message, content: Any) -> bool:
    if _same_payload(row, {**message, "content": content}):
        return True
    if not isinstance(content, str):
        return False
    stripped, _ = strip_leading_message_timestamps(content)
    return stripped != content and _same_payload(row, {**message, "content": stripped})


def _same_timestamp_stripped_payload(row, message):
    content = message.get("content")
    if not isinstance(content, str):
        return False
    stripped, _ = strip_leading_message_timestamps(content)
    return stripped != content and _same_payload(row, {**message, "content": stripped})


def _matching_active_ids(
    holder: StoreHolder, conn, session_id: str, message: dict[str, Any], watermark: Optional[int] = None,
) -> list[int]:
    """Active row ids whose stored role and content equal *message*. Empty when it was never persisted.

    Only rows at or below *watermark*: the compressor held its history at the snapshot, so a later
    equal row is another surface's append and must stay live as concurrent tail.
    """
    content = message.get("content")
    if not isinstance(content, str):
        return []
    stored = _encode_content(_loaded_view_content(message.get("role", "unknown"), content))
    bound = watermark is not None
    return [int(row["id"]) for row in conn.execute(
        "SELECT id FROM messages WHERE session_id = ? AND active = 1 AND role = ? AND content = ?"
        f"{' AND id <= ?' if bound else ''}",
        (session_id, message.get("role"), stored, *((int(watermark),) if bound else ()))).fetchall()]


def _held_row_matches(
    holder: StoreHolder, conn, session_id: str, message: dict[str, Any], claimed: set[int],
    watermark: Optional[int], persisted: bool,
) -> Optional[list[int]]:
    """The one row *message* can be, ``[]`` when it names none safely, None when that is ambiguous.

    A row is a candidate only if it is active at or below the watermark (all the compressor saw)
    and its stored uid does not contradict the dict's. The uid wins first: the one live row it names
    is the dict's when it still holds the dict's payload or another dict already claimed it. When the
    payloads differ, the row snapshot the load stamped decides: an unchanged row was only re-rendered
    in memory (gateway timestamps, a pruned tool result), so it is the dict's; a changed row was edited
    after the load and names nothing (it stays live, with the edit). A dict without a snapshot still
    matches its uid row when stripping a leading gateway timestamp restores the stored payload, and
    otherwise names nothing. A uid that only names rows that left active history names
    nothing, unless another compaction summarized them after the load: then this held history is stale
    and the commit declines (:class:`HeldRowRewrittenError`) instead of publishing a second summary.
    Otherwise equal text decides, and only for a dict that came from storage (persist marker or snapshot,
    which must then equal the row's): an unpersisted turn's text names no stored row, though repeated
    open text still abandons the proof as ambiguous. A snapshot no equal-text row holds (the load
    rewrote the text) names the row holding that version; when none does, the row changed after the
    load and names nothing, or another compaction summarized it and the commit declines. Rows another dict
    already claimed are taken out only to break a tie, so a fresh uid never claims a different
    occurrence, and a duplicate of a claimed dict is a no-op rather than an abandoned proof.
    """
    from persistence.sqlite.conversation._store.transcript_repair import transcript_row_snapshot

    snapshot = message.get(DB_ROW_SNAPSHOT) if isinstance(message.get(DB_ROW_SNAPSHOT), str) else None
    uid = message_uid_or_none(message)
    if uid:
        named = conn.execute("SELECT * FROM messages WHERE session_id = ? AND message_uid = ?",
                             (session_id, uid)).fetchall()
        live = [row for row in named if row["active"] and (watermark is None or row["id"] <= watermark)]
        if len(live) == 1:
            row_id = int(live[0]["id"])
            if row_id in claimed or _same_payload(live[0], message):
                return [row_id]
            if snapshot is not None:
                return [row_id] if snapshot == transcript_row_snapshot(live[0]) else []
            return [row_id] if _same_timestamp_stripped_payload(live[0], message) else []
        if not live and any(not row["active"] for row in named):
            if (persisted or snapshot is not None) and any(not row["active"] and row["compacted"] for row in named):
                from persistence.sqlite._state.errors import HeldRowRewrittenError
                raise HeldRowRewrittenError(
                    f"held history of session {session_id} was summarized by another compaction before the commit")
            return []
    text = _matching_active_ids(holder, conn, session_id, message, watermark)
    if snapshot is not None:
        text = [int(row["id"]) for row in conn.execute(
            f"SELECT * FROM messages WHERE id IN ({_placeholders(text)})", text)
            if transcript_row_snapshot(row) == snapshot] if text else []
        if not text:
            # The load may have rewritten the text (stripped padding): the snapshot alone names the row.
            versions = [row for row in conn.execute(
                "SELECT * FROM messages WHERE session_id = ? AND role = ?", (session_id, message.get("role")))
                if transcript_row_snapshot(row) == snapshot]
            text = [int(row["id"]) for row in versions
                    if row["active"] and (watermark is None or row["id"] <= watermark)]
            if not text:
                if any(not row["active"] and row["compacted"] for row in versions):
                    from persistence.sqlite._state.errors import HeldRowRewrittenError
                    raise HeldRowRewrittenError(
                        f"held history of session {session_id} was summarized by another compaction before the commit")
                return []  # no row still holds the loaded version: it changed after the load and stays live
    uids = {int(row["id"]): row[MESSAGE_UID] for row in conn.execute(
        f"SELECT id, message_uid FROM messages WHERE id IN ({_placeholders(text)})", text)} if uid and text else {}
    open_rows = [row_id for row_id in text if row_id not in claimed and uids.get(row_id) in (None, "", uid)]
    if len(open_rows) > 1:
        return None
    if not persisted and snapshot is None:
        return []
    if open_rows or claimed.intersection(text):
        return open_rows
    return None if persisted else []


def _matching_retired_ids(
    holder: StoreHolder, conn, session_id: str, retired: dict[str, Any], watermark: Optional[int] = None,
) -> list[int]:
    """Active rows equal to a row the alternation repair retired without an id.

    Matched on role, loaded-view content (an empty assistant stores ``None`` or ``""``), tool_call_id
    and the ids of its tool calls. Only rows at or below *watermark*: the repair ran on a load taken
    before the snapshot, so a later equal row is another surface's append.
    """
    role = str(retired.get("role") or "")
    bound = watermark is not None
    rows = conn.execute(
        "SELECT id, content, tool_call_id, tool_calls FROM messages WHERE session_id = ? AND active = 1 "
        f"AND role = ?{' AND id <= ?' if bound else ''} ORDER BY id",
        (session_id, role, *((int(watermark),) if bound else ()))).fetchall()
    want_calls = list(retired.get("tool_call_ids") or ())
    matches = []
    for row in rows:
        content = _loaded_view_content(role, _decode_content(row["content"]))
        if (content or None) != (retired.get("content") or None):
            continue
        if (row["tool_call_id"] or None) != (retired.get("tool_call_id") or None):
            continue
        calls = _parse_tool_calls(row["tool_calls"]) or []
        ids = [call.get("id") for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []
        if ids != want_calls:
            continue
        matches.append(int(row["id"]))
    return matches


def _merged_user_run(
    holder: StoreHolder, conn, session_id: str, message: dict[str, Any], watermark: Optional[int] = None,
) -> Optional[list[int]]:
    """Active rows an alternation repair merged into *message*: ``[]`` for none, None when ambiguous.

    A reload without row ids turns a durable ``user;user`` pair (a prompt that never got its reply)
    into one dict equal to neither row. Read as an unpersisted turn, its rows would be re-sequenced
    after the compacted set like concurrent appends, behind the turn that is running.
    Only a dict the repair stamped: a prompt that was never persisted can carry the same text as
    rows another surface appended, and those were never held.
    Only rows at or below *watermark*: the repair ran on a load taken before the snapshot, so a
    run appended later that joins to the same text is another surface's, not the merged one.
    """
    content, width = message.get("content"), _merged_width(message.get(MERGED_DURABLE_ROWS))
    if message.get("role") != "user" or not isinstance(content, str) or not width:
        return []
    content, _ = strip_leading_message_timestamps(content)
    bound = watermark is not None
    rows = [
        (int(row["id"]), row["role"], _loaded_view_content(row["role"], _decode_content(row["content"])))
        for row in conn.execute(
            f"SELECT id, role, content FROM messages WHERE session_id = ? AND active = 1"
            f"{' AND id <= ?' if bound else ''} ORDER BY id",
            (session_id, *((int(watermark),) if bound else ()))).fetchall()]
    # Dropping an orphan can make user rows adjacent only in the repaired view.
    # Skip only uniquely proved retired originals, never arbitrary intervening rows.
    retired_ids = set()
    for retired in message.get(RETIRED_DURABLE_ROWS) or ():
        if retired.get(OWN_ROW):
            continue
        matches = _matching_retired_ids(holder, conn, session_id, retired, watermark)
        if len(matches) != 1:
            return None
        retired_ids.update(matches)
    rows = [row for row in rows if row[0] not in retired_ids]
    runs = _adjacent_user_runs(rows, content, width)
    if len(runs) > 1:
        return None
    return runs[0] if runs else []


def _proved_coverage(
    holder: StoreHolder, conn, session_id: str, covered_ids: Optional[list[int]],
    unresolved_held: Optional[list[dict[str, Any]]], watermark: Optional[int] = None,
) -> Optional[tuple[list[int], _CoverageTail]]:
    """``(ids safe to archive as summarized, ids merged into another held dict)``, or None when
    a durable held row cannot be named.

    An unresolved dict that still carries the persist marker was loaded from the DB.
    Failing to name it means the watermark path, which archives the rows the compressor
    saw, including ones whose ids were stripped. A marker-less miss is an unpersisted
    turn: it names nothing, and it is not a reason to abandon the ids we do have.
    Several active rows with the same content are ambiguous, so that also abandons,
    and so does a merged dict whose run cannot be named.
    The second set holds only merges the caller could not count: a dict that lists its
    own ``_absorbed_row_ids`` is already counted in ``tail_count``.
    """
    if covered_ids is None:
        return None

    proved = [int(row_id) for row_id in covered_ids if isinstance(row_id, int) and row_id > 0]
    merged_away: set[int] = set()
    groups: list[tuple[tuple[Any, ...], tuple[int, ...]]] = []
    # Dicts that carry a uid name their rows first, so a pre-uid dict of the same text sees only what is left.
    for message in sorted(unresolved_held or (), key=lambda m: not (isinstance(m, dict) and message_uid_or_none(m))):
        if not isinstance(message, dict):
            continue
        if message.get(RETIRED_ROW):
            # A row the repair dropped behind another held dict: that dict stands for it in the tail.
            # The dict's own row, recorded before a fold rewrote its text, is its own tail slot.
            matches = _matching_retired_ids(holder, conn, session_id, message, watermark)
            if len(matches) != 1:
                return None
            proved.extend(matches)
            if not message.get(OWN_ROW):
                merged_away.update(matches)
            continue
        retired_records = [row for row in message.get(RETIRED_DURABLE_ROWS) or () if isinstance(row, dict)]
        retired_group: list[int] = []
        for record in retired_records:
            rec_matches = _matching_retired_ids(holder, conn, session_id, record, watermark)
            if len(rec_matches) != 1:
                return None
            retired_group.extend(rec_matches)
        # A folded assistant's own row is named by its OWN_ROW record above. Its combined text never
        # existed in storage, so matching it by content could only claim another surface's row.
        if any(row.get(OWN_ROW) for row in retired_records):
            if retired_group:
                for key in _tail_keys(message):
                    groups.append((key, tuple(dict.fromkeys(retired_group))))
            continue
        # The stamp is provenance and text is not: a surface may have re-rendered the dict since the
        # repair (gateway timestamps), and a later row can equal the merged text. So the run is
        # resolved first, and a stamped dict that names none is still durable, never an unpersisted turn.
        run = _merged_user_run(holder, conn, session_id, message, watermark)
        if run is None or (message.get(MERGED_DURABLE_ROWS) and not run):
            return None
        matches = [] if run else _held_row_matches(
            holder, conn, session_id, message, set(proved), watermark, bool(message.get(_DB_PERSISTED_MARKER)))
        if matches is None:
            return None
        matched = matches or run
        proved.extend(matched)
        merged_away.update(set(run[1:]) - set(message.get(ABSORBED_ROW_IDS) or ()))
        if retired_group and matched:
            for key in _tail_keys(message):
                groups.append((key, tuple(dict.fromkeys([*matched, *retired_group]))))
    return list(dict.fromkeys(proved)), _CoverageTail(frozenset(merged_away), tuple(groups))


def _uncounted_merged_rows(tail: list[dict[str, Any]]) -> int:
    """Durable rows behind the carried *tail* beyond one per dict, for the positional rewind.

    The watermark path cannot name a merged dict's run, so it widens by the stamp, less the
    rows the dict lists in ``_absorbed_row_ids``: those are already counted in ``tail_count``.
    Rows the repair dropped behind a dict, or folded into an assistant turn, on a reload
    without ids are in neither, so their count is added. A dict that holds a ``_row_id`` was
    written back as a single row by an earlier compaction.
    """
    def behind(message: dict[str, Any]) -> int:
        merged, unnamed = message.get(MERGED_DURABLE_ROWS), message.get(UNNAMED_DURABLE_ROWS)
        unlisted = merged - 1 - len(message.get(ABSORBED_ROW_IDS) or ()) if type(merged) is int else 0
        return max(0, unlisted) + (unnamed if type(unnamed) is int else 0)

    return sum(
        behind(message) for message in tail
        if isinstance(message, dict) and not isinstance(message.get("_row_id"), int))


def _newer_live_switch(conn, session_id: str, compacted_messages: list[dict[str, Any]]) -> tuple[Optional[int], set[int]]:
    """The live model switch newer than the one *compacted_messages* carry, with the carrying dicts' indexes.

    A switch deactivates the markers before it (``deactivate_messages_by_display_kind``), so when every carried
    switch names its row (``_row_id`` or uid) and none of those names the live switch, the live one landed after
    the load: the watermark path keeps it live after the compacted set, below the watermark too, and the carried
    copy yields to it as in ``_named_row_plan``. An unnamed carried switch is never matched by text: ``(None, ...)``.
    """
    carried = {index: message for index, message in enumerate(compacted_messages)
               if isinstance(message, dict) and message.get("display_kind") == "model_switch"}
    row_ids = {m.get("_row_id") for m in carried.values() if isinstance(m.get("_row_id"), int)}
    uids = {uid for uid in map(message_uid_or_none, carried.values()) if uid is not None}
    if not carried or not all(isinstance(m.get("_row_id"), int) or message_uid_or_none(m) for m in carried.values()):
        return None, set()
    live = conn.execute(f"SELECT id, {MESSAGE_UID} FROM messages WHERE session_id = ? AND active = 1 "
                        "AND display_kind = 'model_switch' ORDER BY id DESC", (session_id,)).fetchall()
    if not live or any(int(row["id"]) in row_ids or (row[MESSAGE_UID] or None) in uids for row in live):
        return None, set()
    return int(live[0]["id"]), set(carried)


def _retire_inserted_switches(conn, session_id: str, newest_before: int) -> int:
    """Deactivate the model switches the commit just inserted (ids above *newest_before*): the newer live switch,
    cloned after them, replaces them exactly as a switch after the commit would. Returns how many."""
    return conn.execute("UPDATE messages SET active = 0 WHERE session_id = ? AND id > ? "
                        "AND display_kind = 'model_switch' AND active = 1", (session_id, newest_before)).rowcount


def _named_row_plan(
    holder: StoreHolder, conn, session_id: str, compacted_messages: list[dict[str, Any]], unseen: list[int],
    covered_active: list[int], carried_ids: list[int], tail_count: int, merged_away: set[int],
) -> tuple[list[int], list[int], bool]:
    """Return the unseen rows to clone, the original rows superseded by those copies or the retained tail, and
    whether an unseen model switch supersedes the carried one."""
    # An unseen row the compacted set already carries is superseded by that copy, not cloned (#137197).
    carried_unseen, weak_claims = _carried_tail_ids(holder, conn, unseen, compacted_messages)
    clone_ids = [row_id for row_id in unseen if row_id not in carried_unseen]
    # A model switch is a singleton, not another user turn: each switch deactivates the markers before it
    # (deactivate_messages_by_display_kind). Legacy clients carry it without a row stamp, so ownership is never
    # inferred by text: the unseen switch is ordered after the compacted set, as if it landed after this commit,
    # and supersedes the carried one the same way. Refusing instead would fail every retry of the same history.
    pivot_superseded = bool(clone_ids) and any(m.get("display_kind") == "model_switch" for m in compacted_messages) and bool(
        conn.execute(f"SELECT 1 FROM messages WHERE id IN ({_placeholders(clone_ids)}) "
                     "AND display_kind = 'model_switch' LIMIT 1", clone_ids).fetchone())
    tail = _carried_tail_window(conn, session_id, compacted_messages, tail_count)
    carrying = set(carried_unseen.values())
    rewind_ids = list(carried_ids)
    if any(index not in carrying for index in tail):
        rewind_ids += _tail_originals(conn, covered_active, [
            compacted_messages[index] for index in tail if index not in carrying], merged_away)
    # A weak claim (a rewritten carry naming the row) is archived as compacted history, never rewound out of display.
    rewind_ids += [row_id for row_id in unseen if row_id not in weak_claims]
    rewind_ids = list(dict.fromkeys(rewind_ids))
    return clone_ids, rewind_ids, pivot_superseded


def _carried_tail_window(conn, session_id: str, compacted_messages: list[dict[str, Any]], tail_count: int) -> list[int]:
    """Indices of the newest *tail_count* compacted dicts that stand for a stored row.

    The caller leaves this turn's not-yet-stored dicts out of *tail_count* (their rows do not exist to
    rewind). A dict is such a turn by identity: no row id, snapshot, persist marker or repair count, and
    a uid no live row of the session carries. Skipping it keeps the window on the copies the count is for, so
    the oldest carried copy is not left beside its compacted original.
    """
    def _unstored(message: Any) -> bool:
        if not isinstance(message, dict) or any(message.get(key) for key in (
                "_row_id", ABSORBED_ROW_IDS, DB_ROW_SNAPSHOT, _DB_PERSISTED_MARKER, MERGED_DURABLE_ROWS, UNNAMED_DURABLE_ROWS)):
            return False
        uid = message_uid_or_none(message)
        return bool(uid) and conn.execute("SELECT 1 FROM messages WHERE session_id = ? AND message_uid = ? AND active = 1 LIMIT 1",
                                          (session_id, uid)).fetchone() is None

    window: list[int] = []
    index = len(compacted_messages)
    while len(window) < int(tail_count) and index > 0:
        index -= 1
        if not _unstored(compacted_messages[index]):
            window.append(index)
    return window[::-1]


def _holds_version(row, message: dict[str, Any]) -> bool:
    """Whether *message* is a copy of *row* as stored now: an equal payload, a re-render (gateway timestamps,
    a summary merged in) whose load-time snapshot still equals the row's version, a gateway-timestamp
    re-render whose stripped content matches, or a summary merge whose pre-merge content (raw or
    timestamp-stripped) matches."""
    if _copy_of_current_row(row, message) or _same_content_or_timestamp_stripped(row, message, message.get("content")):
        return True
    return (message.get(PRE_MERGE_CONTENT) is not None
            and _same_content_or_timestamp_stripped(row, message, message[PRE_MERGE_CONTENT]))


def _covered_merged_run(ordered_rows, merged_away: Collection[int], taken: list[int], message: dict[str, Any]) -> list[int]:
    """Match an id-less ``MERGED_DURABLE_ROWS`` tail dict to its unique adjacent user run in *ordered_rows*."""
    width = _merged_width(message.get(MERGED_DURABLE_ROWS))
    raw = message.get(PRE_MERGE_CONTENT) if message.get(PRE_MERGE_CONTENT) is not None else message.get("content")
    if message.get("role") != "user" or not isinstance(raw, str) or not width:
        return []
    content, _ = strip_leading_message_timestamps(raw)
    taken_set = set(taken)
    # Skip non-user rows retired behind a merge so adjacent user rows still form a contiguous run.
    seq = [(rid, row["role"], _loaded_view_content(row["role"], _decode_content(row["content"])))
           for rid, row in ordered_rows
           if rid not in taken_set and not (rid in merged_away and row["role"] != "user")]
    runs = _adjacent_user_runs(seq, content, width)
    return runs[0] if len(runs) == 1 else []


def _tail_originals(conn, covered_active: list[int], tail: list[dict[str, Any]], tail_provenance: Any) -> list[int]:
    """The summarized rows the carried *tail* dicts are copies of, by each dict's own identity.

    A dict names its row by ``_row_id`` (when that row still holds its payload, a snapshot-proved
    re-render, a gateway-timestamp re-render, or its pre-merge content) and the rows it lists in
    ``_absorbed_row_ids``, else (a folded/retired survivor proved in ``_proved_coverage``) its proved
    group of original rows, else (an id-less ``MERGED_DURABLE_ROWS >= 2`` dict) its unique adjacent
    user run in *covered_active*, else by its uid (same rule), else (a pre-uid dict) by the one row
    its snapshot names or the row holding its payload at its stored clock tick. A dict naming no row
    at all (a plugin engine's bare copy) then takes the newest covered row still holding its payload
    that no named dict took. A dict that names no covered row (unpersisted, or its row changed after
    the load and stays live) rewinds nothing.
    """
    provenance = tail_provenance if isinstance(tail_provenance, _CoverageTail) else _CoverageTail(frozenset(tail_provenance or ()))
    merged_away = provenance.merged_away
    group_map: dict[tuple[Any, ...], list[tuple[int, ...]]] = {}
    for key, group_ids in provenance.groups:
        group_map.setdefault(key, []).append(group_ids)

    def _ids(message: dict[str, Any]) -> list[int]:
        return [i for i in (message.get("_row_id"), *(message.get(ABSORBED_ROW_IDS) or ()))
                if isinstance(i, int) and not isinstance(i, bool) and i > 0]

    def _matched_group(message: dict[str, Any]) -> list[int]:
        for key in _tail_keys(message):
            candidates = group_map.get(key)
            if candidates and len(candidates) == 1:
                return [i for i in candidates[0] if i in rows and i not in taken]
        return []

    rows: dict[int, Any] = {}
    for chunk in _id_chunks(covered_active):
        for row in conn.execute(f"SELECT * FROM messages WHERE id IN ({_placeholders(chunk)})", chunk):
            rows[int(row["id"])] = row
    ordered_rows = [(rid, rows[rid]) for rid in covered_active if rid in rows]
    taken: list[int] = []

    def _names_a_row(m: dict[str, Any]) -> bool:
        return bool(_ids(m) or message_uid_or_none(m) or m.get(DB_ROW_SNAPSHOT) or m.get("timestamp") is not None
                    or _merged_width(m.get(MERGED_DURABLE_ROWS))
                    or any(k in group_map for k in _tail_keys(m)))

    # Dicts that name a row (id, proved folded group, merged user run, uid, load snapshot, or clock tick) take theirs
    # first; a dict naming nothing (a plugin engine's bare copy) then takes the newest covered row holding its payload.
    held = [m for m in reversed(tail) if isinstance(m, dict)]
    for message in sorted(held, key=lambda m: not _names_a_row(m)):
        if ids := _ids(message):
            row_id = message.get("_row_id")
            taken += [i for i in ids if i in rows and i not in taken
                      and (i != row_id or _holds_version(rows[i], message))]
            continue
        if group_ids := _matched_group(message):
            taken.extend(group_ids)
            continue
        if _merged_width(message.get(MERGED_DURABLE_ROWS)):
            taken.extend(_covered_merged_run(ordered_rows, merged_away, taken, message))
            continue
        uid = message_uid_or_none(message)
        if uid is None and isinstance(message.get(DB_ROW_SNAPSHOT), str):
            # A load snapshot names one version: another row with equal text is a different occurrence.
            named = [i for i, row in rows.items() if i not in taken and _copy_of_current_row(row, message)]
        elif uid is None and message.get("timestamp") is not None:
            # A pre-uid load keeps the row's clock tick (``_legacy_coverage_id``): equal text at another tick is
            # another surface's occurrence.
            named = [i for i, row in rows.items() if i not in taken and row["timestamp"] == message["timestamp"]
                     and _same_payload(row, message)]
        else:
            named = [i for i, row in rows.items() if i not in taken and (uid is None or row[MESSAGE_UID] == uid)
                     and _holds_version(row, message)]
        if named and (uid is None or len(named) == 1):
            taken.append(max(named))
    return taken
