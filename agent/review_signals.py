"""The self-learning cadence a turn ended on, for ``post_llm_call`` (``review_signals``).

Hermes runs its background memory/skill review on two counters: user turns since the last
memory review (``memory.nudge_interval``) and tool-calling iterations since the last skill review
(``skills.creation_nudge_interval``). A plugin that does its own after-turn work (a review-style
:meth:`PluginContext.fork_session`, say) can follow the same cadence instead of counting tool calls
itself. ``post_llm_call`` fires before the review decision, so the due flags here are the exact
values that decision uses: :func:`skill_review_due` and :func:`memory_review_due` are evaluated
once at turn end (after any mid-turn ``memory``/``skill_manage`` call reset its counter) and passed
both to the hook and to the spawn. A due counter restarts only once the review is actually
scheduled (:func:`settle_review_counters`), so a turn that ends without one carries the review to
the next completed turn; when Hermes forks no review for the agent it restarts on the due turn as
before, keeping the cadence a plugin follows.
"""

from __future__ import annotations

from typing import Any, NoReturn


def _read_only(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise TypeError("review_signals is read-only")


class ReviewSignals(dict):
    """A read-only ``dict``: one instance reaches every ``post_llm_call`` callback, so no plugin may
    change what the next one reads. Plain ``dict`` on the wire (plugin host) and through copy/pickle."""

    __setitem__ = __delitem__ = __ior__ = _read_only  # type: ignore[assignment]
    clear = pop = popitem = setdefault = update = _read_only  # type: ignore[assignment]

    def __reduce__(self):
        return (ReviewSignals, (dict(self),))


def memory_review_due(agent: Any) -> bool:
    """The memory-review trigger: enough user turns since the last memory review (or ``memory``
    call) and the built-in memory store is available."""
    return bool(
        "memory" in agent.valid_tool_names
        and agent._memory_store
        and agent._memory_nudge_interval > 0
        and agent._turns_since_memory >= agent._memory_nudge_interval
    )


def settle_review_counters(agent: Any, *, review_memory: bool, review_skills: bool, scheduled: bool) -> None:
    """Restart each due counter once its review was scheduled, or when this agent never forks one
    (cron, subagent, disabled in config). An unscheduled due review (interrupted, empty, vetoed,
    spawn raised) keeps its counter so the next completed turn schedules it once."""
    if not (review_memory or review_skills):
        return
    if not scheduled and background_review_enabled(agent):
        return
    if review_memory:
        agent._turns_since_memory = 0
    if review_skills:
        agent._iters_since_skill = 0


def skill_review_due(agent: Any) -> bool:
    """The skill-review trigger: enough tool-calling iterations since the last skill review (or
    ``skill_manage`` call) and the agent can manage skills at all."""
    return (
        agent._skill_nudge_interval > 0
        and agent._iters_since_skill >= agent._skill_nudge_interval
        and "skill_manage" in agent.valid_tool_names
    )


def background_review_enabled(agent: Any) -> bool:
    """Whether a due automatic review would actually be forked for this agent: not suppressed for
    it (cron), not a delegated child, and ``auxiliary.background_review.enabled`` (fail-open)."""
    if getattr(agent, "skip_background_review", False) or getattr(agent, "_delegate_depth", 0) > 0:
        return False
    from agent.background_review import load_background_review_settings

    return load_background_review_settings()[0]


def build_review_signals(agent: Any, *, memory_review_due: bool, skill_review_due: bool) -> ReviewSignals:
    """``post_llm_call``'s ``review_signals`` for the turn ``agent`` is finalizing; counters are the
    values at hook time (a due skill review resets its counter only after the hook). The memory
    counter reads 0 on a due turn, the value it restarts at, as it always has."""
    return ReviewSignals(
        tool_iterations_since_skill_review=int(agent._iters_since_skill),
        user_turns_since_memory_review=0 if memory_review_due else int(agent._turns_since_memory),
        skill_review_due=bool(skill_review_due),
        memory_review_due=bool(memory_review_due),
        background_review_enabled=background_review_enabled(agent),
        skill_nudge_interval=int(agent._skill_nudge_interval),
        memory_nudge_interval=int(agent._memory_nudge_interval),
    )
