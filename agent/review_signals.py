"""The self-learning cadence a turn ended on, for ``post_llm_call`` (``review_signals``).

Hermes runs its background memory/skill review on two counters: user turns since the last
memory review (``memory.nudge_interval``) and tool-calling iterations since the last skill review
(``skills.creation_nudge_interval``). A plugin that does its own after-turn work (a review-style
:meth:`PluginContext.fork_session`, say) can follow the same cadence instead of counting tool calls
itself. :func:`skill_review_due` and :func:`memory_review_due` are evaluated once at turn end
(after any mid-turn ``memory``/``skill_manage`` call restarted its counter) and passed both to the
hook, which fires before the review decision, and to the spawn.

A due review the turn could not schedule is carried to the next completed turn
(:func:`settle_review_counters`). When no hook heard about it (interrupted, empty reply) the counter
simply stays due. When ``post_llm_call`` already announced it (veto, spawn raised) the counter
restarts, so a plugin sees each due point once, and ``agent._pending_reviews`` carries the retry.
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
        "memory" in getattr(agent, "valid_tool_names", ())  # a host without tools has no memory tool
        and agent._memory_store
        and agent._memory_nudge_interval > 0
        and agent._turns_since_memory >= agent._memory_nudge_interval
    )


def reviews_to_run(agent: Any, *, memory_due: bool, skills_due: bool) -> tuple[bool, bool]:
    """``(review_memory, review_skills)`` for this turn's spawn: what is due now, plus what an
    earlier turn announced but could not schedule."""
    pending = getattr(agent, "_pending_reviews", ())
    return memory_due or "memory" in pending, skills_due or "skills" in pending


def settle_review_counters(
    agent: Any, *, memory_due: bool, skills_due: bool, scheduled: bool, announced: bool,
) -> None:
    """Close the turn's review decision. ``announced``: ``post_llm_call`` ran with these due flags.

    Scheduled, or an agent that never forks a review (cron, subagent, disabled in config): restart
    the due counters, nothing is pending. Otherwise the review is still owed: see the module docs."""
    pending = frozenset(getattr(agent, "_pending_reviews", ()))
    if not (memory_due or skills_due or pending):
        return
    if scheduled or not background_review_enabled(agent):
        agent._pending_reviews = frozenset()
    elif announced:
        agent._pending_reviews = pending | {
            scope for scope, due in (("memory", memory_due), ("skills", skills_due)) if due}
    else:
        return
    if memory_due:
        agent._turns_since_memory = 0
    if skills_due:
        agent._iters_since_skill = 0


def note_saved_by_model(agent: Any, tool_name: str) -> None:
    """The model's own successful ``memory``/``skill_manage`` call does that review's job: restart
    its counter and drop a retry still owed."""
    if tool_name == "memory":
        agent._turns_since_memory, scope = 0, "memory"
    else:
        agent._iters_since_skill, scope = 0, "skills"
    agent._pending_reviews = frozenset(getattr(agent, "_pending_reviews", ())) - {scope}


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
