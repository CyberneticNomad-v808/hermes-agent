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


def test_merged_pair_inside_carried_tail_with_edited_row_keeps_prior_answer_in_recall():
    """A merged user pair inside the carried tail alongside an edited row rewinds only the
    carried rows (U1, U2, A1, A2) and never widens back onto an earlier summarized answer (A0)."""
    with _BACKEND_FACTORIES["sqlite"]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="m2", source="cli"))
        for role, text in (
            ("user", "question Q0"),
            ("assistant", "uniquea0answer zero"),
            ("user", "first merged U1"),
            ("user", "second merged U2"),
            ("assistant", "answer A1"),
            ("user", "question Q2"),
            ("assistant", "answer A2"),
        ):
            repo.append("m2", NewMessage(role=role, content=text))
        held = [m.as_openai_message() for m in repo.read_conversation("m2", ConversationRequest(repair_alternation=True))]
        mark = int(repo.active_watermark("m2").last_active)
        store.holder()._conn.execute(
            "UPDATE messages SET content = ? WHERE session_id = ? AND content = ?",
            ("question Q2 edited", "m2", "question Q2"),
        )
        covered, unresolved = coverage_for_commit(None, "m2", held, persistence=store)
        tail = [dict(m) for m in held[-4:]]  # [merged(U1+U2), A1, Q2, A2]
        commit_compaction(None, store, "m2", [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *tail],
                          watermark=mark, tail_count=4, covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("m2", TranscriptRead(view=TranscriptView.ALL)))
        a0 = next(r for r in rows if r.content == "uniquea0answer zero")
        u1 = next(r for r in rows if r.content == "first merged U1")
        u2 = next(r for r in rows if r.content == "second merged U2")
        assert a0.visibility.value == "compaction_archived"
        assert u1.visibility.value == "rewound" and u2.visibility.value == "rewound"
        assert len(store.search.search_messages("uniquea0answer", session_ids=["m2"])) == 1


def test_edited_tail_sliding_past_merged_pair_does_not_rewind_earlier_prompts():
    """[U1, U2, alpha, Q(edited)] with tail [alpha, Q] keeps U1 and U2 in recall."""
    with _BACKEND_FACTORIES["sqlite"]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="m3", source="cli"))
        for role, text in (
            ("user", "uniquefirstprompt u1"),
            ("user", "uniquesecondprompt u2"),
            ("assistant", "alpha answer"),
            ("user", "question Q"),
        ):
            repo.append("m3", NewMessage(role=role, content=text))
        held = [m.as_openai_message() for m in repo.read_conversation("m3", ConversationRequest(repair_alternation=True))]
        mark = int(repo.active_watermark("m3").last_active)
        store.holder()._conn.execute(
            "UPDATE messages SET content = ? WHERE session_id = ? AND content = ?",
            ("question Q edited", "m3", "question Q"),
        )
        covered, unresolved = coverage_for_commit(None, "m3", held, persistence=store)
        tail = [dict(m) for m in held[-2:]]  # [alpha, Q]
        commit_compaction(None, store, "m3", [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *tail],
                          watermark=mark, tail_count=2, covered_ids=covered, unresolved_held=unresolved)
        assert len(store.search.search_messages("uniquefirstprompt", session_ids=["m3"])) == 1
        assert len(store.search.search_messages("uniquesecondprompt", session_ids=["m3"])) == 1


@pytest.mark.parametrize("backend_name", sorted(_BACKEND_FACTORIES))
def test_snapshotless_timestamped_tail_carry_rewinds_original_on_both_backends(backend_name):
    """A snapshot-less uid prompt with a gateway timestamp carried in the tail rewinds its original
    on both SQLite and in-memory backends so recall finds it once."""
    with _BACKEND_FACTORIES[backend_name]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="tst", source="cli"))
        repo.append("tst", NewMessage(role="user", content="older ask"))
        repo.append("tst", NewMessage(role="assistant", content="older reply"))
        repo.append("tst", NewMessage(role="user", content="uniquetskey carried prompt"))
        held = [m.as_openai_message() for m in repo.read_conversation("tst")]
        assert "_db_row_snapshot" not in held[-1] and "message_uid" in held[-1]
        held[-1]["content"] = "[Tue 2026-12-22 10:00:00 CET] " + held[-1]["content"]
        mark = int(repo.active_watermark("tst").last_active)
        covered, unresolved = coverage_for_commit(None, "tst", held, persistence=store)
        carry = dict(held[-1])
        commit_compaction(None, store, "tst", [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, carry],
                          watermark=mark, tail_count=1, covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("tst", TranscriptRead(view=TranscriptView.ALL)))
        original = next(r for r in rows if r.content == "uniquetskey carried prompt")
        assert original.visibility.value == "rewound"
        assert len(store.search.search_messages("uniquetskey", session_ids=["tst"])) == 1


@pytest.mark.parametrize("backend_name", sorted(_BACKEND_FACTORIES))
def test_snapshotless_timestamped_summary_merged_tail_carry_rewinds_original(backend_name):
    """A snapshot-less uid prompt with a gateway timestamp AND a merged summary still rewinds its
    original on both backends via timestamp-stripped _pre_merge_content."""
    with _BACKEND_FACTORIES[backend_name]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="tstm", source="cli"))
        repo.append("tstm", NewMessage(role="user", content="older ask"))
        repo.append("tstm", NewMessage(role="assistant", content="older reply"))
        repo.append("tstm", NewMessage(role="user", content="uniquetsmerged carried prompt"))
        held = [m.as_openai_message() for m in repo.read_conversation("tstm")]
        held[-1]["content"] = "[Tue 2026-12-22 10:00:00 CET] " + held[-1]["content"]
        mark = int(repo.active_watermark("tstm").last_active)
        carry = dict(held[-1])
        compressor = ContextCompressor("offline", config_context_length=100000, quiet_mode=True)
        compressor._merge_summary_into_tail_row(carry, "[CONTEXT COMPACTION] old work", "user", True)
        covered, unresolved = coverage_for_commit(None, "tstm", held, persistence=store)
        commit_compaction(None, store, "tstm", [carry], watermark=mark, tail_count=1,
                          covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("tstm", TranscriptRead(view=TranscriptView.ALL)))
        original = next(r for r in rows if r.content == "uniquetsmerged carried prompt")
        assert original.visibility.value == "rewound"
        assert len(store.search.search_messages("uniquetsmerged", session_ids=["tstm"])) == 1


def test_folded_assistant_in_carried_tail_with_edited_row_keeps_prior_user_in_recall():
    """A folded assistant (UNNAMED_DURABLE_ROWS + RETIRED_DURABLE_ROWS) carried alongside an edited
    row rewinds only its own folded rows (A1, A2) and never widens back onto an earlier user row (U0)."""
    with _BACKEND_FACTORIES["sqlite"]() as backend:
        store = backend.open(_SCOPES[0])
        repo = store.messages
        store.sessions.create(NewSession(session_id="fa", source="cli"))
        for role, text in (
            ("user", "uniqueu0prompt initial"),
            ("assistant", "folded part one"),
            ("assistant", "folded part two"),
            ("user", "question Q"),
        ):
            repo.append("fa", NewMessage(role=role, content=text))
        held = [m.as_openai_message() for m in repo.read_conversation("fa", ConversationRequest(repair_alternation=True))]
        mark = int(repo.active_watermark("fa").last_active)
        store.holder()._conn.execute(
            "UPDATE messages SET content = ? WHERE session_id = ? AND content = ?",
            ("question Q edited", "fa", "question Q"),
        )
        covered, unresolved = coverage_for_commit(None, "fa", held, persistence=store)
        tail = [dict(m) for m in held[-2:]]  # [folded(A1+A2), Q]
        commit_compaction(None, store, "fa", [{"role": "user", "content": "[CONTEXT COMPACTION] summary"}, *tail],
                          watermark=mark, tail_count=2, covered_ids=covered, unresolved_held=unresolved)
        rows = list(repo.read_transcript("fa", TranscriptRead(view=TranscriptView.ALL)))
        u0 = next(r for r in rows if r.content == "uniqueu0prompt initial")
        a1 = next(r for r in rows if r.content == "folded part one")
        a2 = next(r for r in rows if r.content == "folded part two")
        assert u0.visibility.value == "compaction_archived"
        assert a1.visibility.value == "rewound" and a2.visibility.value == "rewound"
        assert len(store.search.search_messages("uniqueu0prompt", session_ids=["fa"])) == 1
