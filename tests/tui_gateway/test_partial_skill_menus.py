"""A slash menu short of a skills folder that cannot be listed says so in every reply until the folder is back."""

import errno
import os
from pathlib import Path
import threading

import pytest

import agent.skill_commands as sc
import tools.skills_tool as st
from tests.waiting import wait_until
from tui_gateway import command_discovery as cd
from tui_gateway import server


def _install(root: Path, name: str) -> None:
    (root / name).mkdir(parents=True)
    (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\nb\n", encoding="utf-8")


class _Rig:
    """One session on real ``commands.catalog`` requests and the real ``skills.changed`` watcher pass."""

    def __init__(self, home: Path, repo: Path, roots: dict[str, Path]) -> None:
        self.home, self.repo, self.roots, self.down, self.notices = home, repo, roots, set(), []
        self._now = 0.0

    def menu(self) -> tuple[set[str], bool]:
        """The menu once any background rebuild the request started has landed, and whether it is marked."""
        for _ in range(2):
            reply = vars(server)["handle_request"](
                {"id": "1", "method": "commands.catalog", "params": {"session_id": "s"}})["result"]
            # The threads, not ``_CATALOG_INFLIGHT``: a flight leaves that before it chains its retry.
            wait_until(lambda: not any(t.name == "catalog-revalidate" for t in threading.enumerate()),
                       timeout=30, what="background catalog refreshes finished")
        return {name[4:] for name in reply["skills"] if name.startswith("/in-")}, "skills_incomplete" in reply

    def poll(self) -> int:
        """One due watcher pass; returns the notices it sent."""
        self._now += 100.0
        before = len(self.notices)
        vars(server)["_broadcast_watched_changes"](now=self._now)
        return len(self.notices) - before


@pytest.fixture
def rig(tmp_path, monkeypatch):
    home, repo = tmp_path / "home", tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    roots = {"local": home / "skills", "external": tmp_path / "ext", "project": repo / ".hermes" / "skills"}
    for name, root in roots.items():
        _install(root, f"in-{name}")
    (home / "config.yaml").write_text(
        f"skills:\n  external_dirs: ['{roots['external']}']\n  trusted_project_dirs: ['{repo}']\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setitem(server._sessions, "s", {"profile_home": str(home), "cwd": str(repo)})
    for name in ("_skill_commands_by_key", "_skill_commands_sig_by_key", "_skill_command_gates_by_key",
                 "_partial_maps", "_profile_skill_commands_by_key", "_unserved_scopes", "_scope_recency",
                 "_watching_scopes", "_left_watch_scopes"):
        monkeypatch.setattr(sc, name, {}, raising=False)
    monkeypatch.setattr(sc, "_unserved_forgotten", False)
    monkeypatch.setattr(cd, "_CATALOG_RETRY_DELAY_S", 0.0)
    monkeypatch.setattr(cd, "_CATALOG_REVALIDATE_FLOOR_S", 0.0)  # every request rebuilds, as one 2 s later would
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at", "_change_backoff"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES",
                        {"skills.changed": vars(server)["_CHANGE_WATCHES"]["skills.changed"]})
    rig = _Rig(home, repo, roots)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload=None: rig.notices.append(event))
    real = os.scandir

    def scandir(path="."):
        if any(str(path) == str(roots[name]) for name in rig.down):
            raise OSError(errno.EIO, "injected", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    cd.clear_command_catalog_cache()
    st.clear_skills_cache()
    rig.poll()  # the first pass only seeds
    yield rig
    rig.down.clear()
    cd.clear_command_catalog_cache()
    st.clear_skills_cache()


@pytest.mark.parametrize("warm", [False, True])
def test_a_menu_short_of_a_folder_stays_marked_until_each_folder_is_back(rig, warm):
    if warm:
        assert rig.menu() == ({"local", "external", "project"}, False)
        rig.poll()
    rig.down.update(("external", "project"))
    rig.poll()
    rig.menu()
    rig.poll()
    for _ in range(3):  # each reply after the first is built from the map already published
        assert rig.menu() == ({"local"}, True)
        assert rig.poll() == 0
    assert cd._OWED_SCOPES

    for back, shown, marked in (("external", {"local", "external"}, True),
                                ("project", {"local", "external", "project"}, False)):
        rig.down.discard(back)
        assert rig.poll() == 1
        for _ in range(3):
            assert rig.menu() == (shown, marked)
            assert rig.poll() == 0
    assert not cd._OWED_SCOPES and not sc._partial_maps


def test_a_lost_folder_that_is_then_removed_ends_the_mark_and_the_notices(rig):
    """It signs the same missing as unlistable, so only the watcher's own scan can tell the two apart."""
    rig.down.add("external")
    assert rig.menu() == ({"local", "project"}, True)
    rig.poll()
    assert (rig.menu(), rig.poll()) == (({"local", "project"}, True), 0)
    rig.roots["external"].rename(rig.home / "elsewhere")
    rig.down.clear()
    assert rig.poll() == 1
    for _ in range(3):
        assert rig.menu() == ({"local", "project"}, False)
        assert rig.poll() == 0


def test_a_removed_folder_is_not_announced_while_a_skill_file_cannot_be_read(rig, monkeypatch):
    """The menu's rescan reads each file again, so parses remembered from before the fault settle nothing."""
    rig.down.add("external")
    rig.menu()
    rig.poll()
    rig.roots["external"].rename(rig.home / "elsewhere")
    rig.down.clear()
    read, refused = Path.read_text, [True]

    def read_text(path, *args, **kwargs):
        if refused[0] and path.parent.name == "in-local":
            raise OSError(errno.EMFILE, "Too many open files")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    for _ in range(3):
        assert rig.poll() == 0
        assert rig.menu() == ({"local", "project"}, True)
    refused[0] = False
    assert rig.poll() == 1
    assert (rig.menu(), rig.poll()) == (({"local", "project"}, False), 0)


def test_the_mark_leaves_with_its_map(rig, monkeypatch):
    rig.down.add("external")
    assert rig.menu()[1]
    assert set(sc._partial_maps) == set(sc._skill_commands_by_key)
    monkeypatch.setattr(sc, "_MAX_CACHED_SCOPES", 1)
    with sc._publish_lock:
        sc._publish_scope(sc._skill_commands_by_key, ("other", "home", None), {})
    assert not sc._partial_maps

    assert rig.menu()[1] and sc._partial_maps
    rig.down.clear()
    sc.reload_skills()  # another scope's reload: every map goes, every mark with it
    assert not sc._partial_maps
    assert rig.menu() == ({"local", "external", "project"}, False)
