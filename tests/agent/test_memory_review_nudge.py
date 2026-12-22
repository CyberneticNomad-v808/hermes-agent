"""Background memory/skill review cadence across turn endings (#13075).

Drives the real ``finalize_turn`` (chat-completions loop) and the real
``codex_runtime._finish_codex_turn`` on a real ``AIAgent``. The turn-start memory tick is the
real ``_tick_memory_nudge`` and a mid-turn ``memory`` call goes through the real tool executor;
tool iterations are applied and heavy side effects (persist, trajectory, usage) stubbed by hand.

Invariants: a due review that a turn ends without scheduling (interrupted, empty reply,
``pre_llm_call`` veto, spawn raised) is scheduled exactly once on the next completed turn; a due
turn whose model already saved memory schedules none; an agent that never forks reviews
(``skip_background_review``) schedules none on either runtime and keeps the plain cadence.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent import codex_runtime
from agent.turn_context import PRE_LLM_BLOCK_EXIT_REASON, _tick_memory_nudge
from agent.turn_finalizer import finalize_turn


@pytest.fixture(autouse=True)
def _no_codex_recorders(monkeypatch):
    monkeypatch.setattr(codex_runtime, "_record_codex_app_server_compaction", lambda *a, **k: None)
    monkeypatch.setattr(codex_runtime, "_record_codex_app_server_usage", lambda *a, **k: {})


def _agent(*, skip=False):
    from run_agent import AIAgent

    a = AIAgent(model="openai/gpt-4o-mini", provider="openrouter", api_key="sk-dummy",
                base_url="http://127.0.0.1:9/v1", quiet_mode=True, skip_context_files=True,
                skip_memory=True, skip_background_review=skip, platform="cli")
    a._scheduled = []
    a._spawn_raises = 0
    a._spawn_background_review = MagicMock(side_effect=lambda **kw: _spawn(a, kw))
    for name in ("_save_trajectory", "_cleanup_task_resources", "_persist_session", "clear_interrupt",
                 "_sync_external_memory_for_turn", "_emit_status", "_safe_print",
                 "_apply_persist_user_message_override"):
        setattr(a, name, MagicMock())
    a._session_messages = []
    a._file_mutation_verifier_enabled = lambda: False
    a._stream_callback = None
    a._skill_nudge_interval, a._iters_since_skill = 10, 0
    a._memory_nudge_interval, a._turns_since_memory = 3, 0
    a._memory_store = object()  # the built-in store the memory nudge needs
    a.valid_tool_names = {"skill_manage", "memory"}
    a.iteration_budget = MagicMock(remaining=100, used=5, max_total=100)
    a.max_iterations = 50
    a.context_compressor = None
    a._turn_preflight_display_snapshot = None
    a._turn_received_provider_response = False
    a.session_id = "s"
    a._turn_failed_file_mutations = {}
    a._db_flush_scan_prefix = None
    return a


def _spawn(a, kw):
    if a._spawn_raises:
        a._spawn_raises -= 1
        raise RuntimeError("boom")
    a._scheduled.append(kw)


def _turn(a, runtime, iters=0, *, final="ok", interrupted=False, vetoed=False, save=None):
    _tick_memory_nudge(a)
    if save is not None:
        args = json.dumps({"action": "add", "target": "memory", "content": save})
        call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name="memory", arguments=args))
        rows: list = []
        a._execute_tool_calls_sequential(SimpleNamespace(content="", tool_calls=[call]), rows, "t")
        assert json.loads(rows[-1]["content"])["success"] is (len(save) < 100), rows
    if runtime == "chat":
        a._iters_since_skill += iters
        finalize_turn(
            a, final_response=final, api_call_count=1, interrupted=interrupted, failed=False,
            messages=[{"role": "assistant", "content": final or ""}], conversation_history=[],
            effective_task_id="t", turn_id="turn", user_message="u", original_user_message="u",
            _turn_exit_reason=PRE_LLM_BLOCK_EXIT_REASON if vetoed else "text_response(1)",
        )
    else:
        turn = SimpleNamespace(tool_iterations=iters, final_text=final, interrupted=interrupted, error=None)
        codex_runtime._finish_codex_turn(a, turn, [{"role": "assistant", "content": final}],
                                         original_user_message="u", final_response=final)


def _reviews(a, key):
    """Reviews actually scheduled: spawn calls carrying ``key`` that did not raise."""
    return sum(1 for kw in a._scheduled if kw.get(key))


_ENDINGS = {
    "interrupted": dict(interrupted=True), "empty_final": dict(final=""), "spawn_raises": {},
    "pre_llm_vetoed": dict(vetoed=True),
}


@pytest.mark.parametrize("runtime", ["chat", "codex"])
@pytest.mark.parametrize("kind", ["skill", "memory"])
@pytest.mark.parametrize("ending", list(_ENDINGS))
def test_unscheduled_due_review_runs_once_on_next_completed_turn(runtime, kind, ending):
    if runtime == "codex" and ending == "pre_llm_vetoed":
        pytest.skip("a pre_llm_call veto ends only chat-loop turns")
    a = _agent()
    if ending == "spawn_raises":
        a._spawn_raises = 1
    # Where post_llm_call announced the review the cadence restarts on the due turn; else on the retry.
    announced = runtime == "chat" and ending in ("spawn_raises", "pre_llm_vetoed")
    key = f"review_{'skills' if kind == 'skill' else 'memory'}"
    if kind == "skill":
        _turn(a, runtime, 12, **_ENDINGS[ending])  # due at 10
        _turn(a, runtime, 3)
        _turn(a, runtime, 3)
        assert a._iters_since_skill == (6 if announced else 3)
    else:
        _turn(a, runtime)
        _turn(a, runtime)
        _turn(a, runtime, **_ENDINGS[ending])  # due on the 3rd user turn
        _turn(a, runtime)
        _turn(a, runtime)
        assert a._turns_since_memory == (2 if announced else 1)
    assert _reviews(a, key) == 1


@pytest.mark.parametrize("save, reviews", [("likes tea", 0), ("x" * 200, 1)])
def test_only_a_memory_save_that_landed_replaces_the_due_review(save, reviews):
    from tools.memory_tool import MemoryStore

    a = _agent()
    a._memory_store = MemoryStore(memory_char_limit=100, user_char_limit=100)
    a._memory_store.load_from_disk()
    for n in range(4):
        _turn(a, "chat", save=save if n == 2 else None)
    assert _reviews(a, "review_memory") == reviews


@pytest.mark.parametrize("runtime", ["chat", "codex"])
def test_skip_agents_never_fork(runtime):
    # skip_background_review (cron): nothing forks on either runtime, and the counters keep the
    # plain every-interval cadence instead of growing past the trigger.
    a = _agent(skip=True)
    for _ in range(6):
        _turn(a, runtime, 4)
    assert a._spawn_background_review.call_count == 0
    assert a._turns_since_memory == 0 and a._iters_since_skill == 0
