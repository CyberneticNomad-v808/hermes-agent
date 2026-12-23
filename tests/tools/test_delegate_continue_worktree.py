"""An isolated child that FINISHED is continued in its own worktree, with its work as it left it, or not at all.

Finishing archives and removes the tree but keeps the branch, so making the tree again failed and the continued
child ran, and committed, in the parent's checkout. Only the model is scripted; delegation, git and the terminal
are the real ones.
"""

import contextlib
import json
import os
import sqlite3
import subprocess
import time
from unittest.mock import patch

import pytest

from tests.tools import test_delegate_child_cwd as child_cwd
from tests.tools.test_delegate_child_cwd import _own_tree, _parent, _spawn
from tests.tools.test_delegate_continue import _completion, _ScriptedModel

repo = child_cwd.repo
bound_session_key = child_cwd.bound_session_key

_GIT = "git -c user.name=t -c user.email=t@t"
_STATE = "git status --porcelain; git diff --cached --name-only; git log --format=%s; cat a.txt new.txt sub/n.txt 2>&1"
_DIRTY = "echo staged > a.txt && git add a.txt && echo edited > a.txt && echo n > new.txt && mkdir sub && echo s > sub/n.txt"
_COMMITTED = f"echo child > a.txt && {_GIT} commit -qam child"


def _out(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def _model(*commands):
    """Child turn N runs ``commands[N]`` in its real terminal."""
    from tools.terminal_tool import terminal_tool
    model, seen = _ScriptedModel(), []

    def build(**kw):
        child = model(**kw)
        ok = child.run_conversation.side_effect

        def run_conversation(user_message, **rest):
            seen.append(json.loads(terminal_tool(commands[len(seen)], task_id=rest.get("task_id")))["output"].strip())
            return ok(user_message, **rest)
        child.run_conversation.side_effect = run_conversation
        return child
    return build, seen


def _continue(parent, sid):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(action="continue", subagent_id=sid, message="go on", background=True,
                                   parent_agent=parent))
    if "error" not in out:
        out["completion"] = _completion(out["delegation_id"])
    return out


@pytest.mark.parametrize("isolation_now", [True, False], ids=["enabled", "disabled_since"])
@pytest.mark.parametrize("work", ["true", _COMMITTED, _DIRTY, f"{_COMMITTED} && {_DIRTY}"],
                         ids=["no_work", "committed", "dirty", "both"])
def test_a_finished_child_continues_in_its_own_worktree_with_its_work_unchanged(
        work, isolation_now, repo, bound_session_key, monkeypatch):
    build, seen = _model(f"{work}; {_STATE}", f"{_STATE}; pwd; git symbolic-ref --short HEAD; "
                         f"{_GIT} commit -qam second >/dev/null", f"{_STATE}; pwd")
    parent, main = _parent(), _out("rev-parse", "main", cwd=repo)
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        assert not os.path.exists(_own_tree(repo, sid))
        monkeypatch.setattr("agent.subagents.child_run._get_worktree_isolation", lambda: isolation_now)
        for _ in range(2):  # the second one restores the second run's archive, not the first's
            assert "error" not in (out := _continue(parent, sid)), out

    state, pwd, branch = seen[1].rsplit("\n", 2)
    assert (state, os.path.realpath(pwd), branch) == (
        seen[0], _own_tree(repo, sid), f"hermes-subagent/subagent-{sid}"), seen
    assert os.path.realpath(seen[2].rsplit("\n", 1)[1]) == _own_tree(repo, sid)
    assert ("second" in seen[2]) == (_DIRTY in work), seen
    assert _out("rev-parse", "main", cwd=repo) == main and (repo / "a.txt").read_text() == "a"


@pytest.mark.parametrize("switch", ["switch -c review", "switch --detach"])
def test_wrong_archive_branch_never_runs_the_child(repo, bound_session_key, switch):
    build, seen = _model(f"{_COMMITTED} && git {switch} && {_DIRTY}", "echo wrong-tree")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        before = _out("for-each-ref", cwd=repo)
        assert "does not match" in _continue(parent, sid)["error"]
        assert _out("for-each-ref", cwd=repo) == before
    assert len(seen) == 1


@pytest.mark.parametrize("switch", ["switch -q main", "switch -q --detach main"])
def test_cleanup_keeps_a_continued_childs_commit_after_switching_away(repo, bound_session_key, switch):
    _out("switch", "-qc", "feature", cwd=repo)
    build, seen = _model(_COMMITTED, f"{_GIT} commit -q --allow-empty -m followup && git rev-parse HEAD && git {switch}")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        assert "error" not in _continue(parent, sid)
    assert _out("rev-parse", f"refs/heads/hermes-subagent/subagent-{sid}", cwd=repo).strip() == seen[1].strip()


def _drop_archive(repo, tree, branch):
    _out("update-ref", "-d", f"refs/hermes/archive/{os.path.basename(tree)}", cwd=repo)


def _occupy(repo, tree, branch):
    os.mkdir(tree)
    with open(os.path.join(tree, "mine.txt"), "w") as f:
        f.write("someone else's")


def _other_tree(repo, tree, branch):
    _out("worktree", "add", "-q", tree, "-b", "someone-else", cwd=repo)


def _branch_taken(repo, tree, branch):
    _out("worktree", "add", "-q", str(repo.parent / "review"), branch, cwd=repo)


def _branch_moved(repo, tree, branch):
    _out("branch", "-f", branch, "main", cwd=repo)


@pytest.mark.parametrize("spoil,reason", [
    (_drop_archive, "was deleted and no archive"), (_occupy, "is occupied"), (_other_tree, "is occupied"),
    (_branch_taken, "moved since the archive or is checked out"),
    (_branch_moved, "moved since the archive or is checked out")])
def test_a_worktree_that_cannot_be_given_back_refuses_the_continue_and_touches_nothing(
        spoil, reason, repo, bound_session_key):
    build, seen = _model(f"{_COMMITTED} && {_DIRTY}", f"{_GIT} commit -q --allow-empty -m escaped")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        tree, branch = _own_tree(repo, sid), f"hermes-subagent/subagent-{sid}"
        spoil(repo, tree, branch)
        before = _out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo), _out("status", "-s", cwd=repo)
        for _ in range(2):  # refused, and still claimable: the reason stays the same
            assert reason in _continue(parent, sid)["error"]
        assert before == (_out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo),
                          _out("status", "-s", cwd=repo))
    assert len(seen) == 1


def test_a_restore_that_fails_halfway_is_refused_and_can_be_retried(repo, bound_session_key, monkeypatch):
    from hermes_cli import worktree_archive
    build, seen = _model(f"{_DIRTY}; {_STATE}", f"{_STATE}; pwd")
    parent = _parent()

    def broken(*_a):
        raise worktree_archive.ArchiveError("disk went away")
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        with monkeypatch.context() as m:
            m.setattr(worktree_archive, "_write_raw", broken)
            assert "disk went away" in _continue(parent, sid)["error"]
        assert not os.path.exists(_own_tree(repo, sid)) and len(seen) == 1
        assert "error" not in _continue(parent, sid)
    assert seen[1].rsplit("\n", 1)[0] == seen[0]


def _replace_archive(repo, tree, branch):
    """The child's archive ages out; a reviewer's tree at the same path and branch is archived under the freed name."""
    from hermes_cli.worktree_archive import prune_expired_archives
    from hermes_cli.worktree_sweep import archive_then_remove
    expired = prune_expired_archives(str(repo), 1, now=time.time() + 2 * 86400)
    kept = _out("for-each-ref", f"refs/heads/{branch}", cwd=repo)
    _out("worktree", "add", "-q", tree, *([branch] if kept else ["-b", branch]), cwd=repo)
    with open(os.path.join(tree, "a.txt"), "w") as f:
        f.write("reviewer")
    ref = archive_then_remove(str(repo), tree, reason="review", max_untracked_mb=1, unlock=False, keep_branch=True)[0]
    assert ref == f"refs/hermes/archive/{os.path.basename(tree)}" and expired in ([], [ref])


@pytest.mark.parametrize("work", ["true", _COMMITTED, _DIRTY], ids=["no_work", "committed", "dirty"])
def test_a_replaced_archive_is_never_given_to_the_child(work, repo, bound_session_key):
    build, seen = _model(work, "cat a.txt")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        _replace_archive(repo, _own_tree(repo, sid), f"hermes-subagent/subagent-{sid}")
        before = _out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo)
        for _ in range(2):
            assert ("no archive of its last run" if work == "true" else "different snapshot") in _continue(
                parent, sid).get("error", ""), seen
        assert before == (_out("for-each-ref", cwd=repo), _out("worktree", "list", cwd=repo)) and len(seen) == 1


def test_a_record_without_a_snapshot_id_is_refused_by_name(repo, bound_session_key):
    from agent.subagents.resumable import _db_path_for
    build, seen = _model(_DIRTY, "cat a.txt")
    parent = _parent()
    with patch("run_agent.AIAgent", side_effect=build):
        sid = _spawn(parent, "A")
        with contextlib.closing(sqlite3.connect(_db_path_for(parent).profile_dir / "state.db")) as db, db:
            assert db.execute("UPDATE resumable_subagents SET record_json = json_remove(record_json, "
                              "'$.worktree.archive_sha') WHERE subagent_id = ?", (sid,)).rowcount == 1
        before = _out("for-each-ref", cwd=repo)
        error = _continue(parent, sid).get("error", "")
        assert "predates archive verification" in error and f"hermes worktree restore subagent-{sid}" in error
        assert _out("for-each-ref", cwd=repo) == before and len(seen) == 1
