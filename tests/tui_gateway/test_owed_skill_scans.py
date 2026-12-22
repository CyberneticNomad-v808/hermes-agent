"""The change watcher's rescans of menus answered from a failed skill scan: bounded per pass, fair, quiet."""

import errno
from pathlib import Path

import pytest

import agent.skill_commands as sc
import tools.skills_tool as st
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tui_gateway import command_discovery as cd
from tui_gateway import server


class _Rig:
    """Profiles whose skill files the host refuses to read while they are in ``broken``; files never move."""

    def __init__(self, root: Path) -> None:
        self.root, self.homes, self.broken, self.notices, self.tried = root, [], set(), [], []
        self.menus: dict[Path, bool] = {}
        self._now = 0.0

    def add(self, count: int) -> list[Path]:
        new = [self.root / f"p{len(self.homes) + i:03}" for i in range(count)]
        for home in new:
            (home / "skills" / "own").mkdir(parents=True)
            (home / "skills" / "own" / "SKILL.md").write_text(
                "---\nname: own\ndescription: d\n---\nb\n", encoding="utf-8")
        self.homes += new
        self.broken.update(new)
        return new

    def fetch(self, *homes: Path) -> None:
        for home in homes:
            token = set_hermes_home_override(str(home))
            try:
                self.menus[home] = "/own" in cd.command_catalog(load_cfg=dict)["skills"]
            finally:
                reset_hermes_home_override(token)

    def poll(self) -> int:
        """One due watcher pass; returns the notices it sent. ``tried``: the profiles it scanned again."""
        self._now += 100.0
        self.tried.clear()
        before = len(self.notices)
        vars(server)["_broadcast_watched_changes"](now=self._now)
        return len(self.notices) - before


@pytest.fixture
def rig(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    (launch / "skills").mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server, "_hermes_home", str(launch))
    for name in ("_skill_commands_by_key", "_skill_commands_sig_by_key", "_skill_command_gates_by_key",
                 "_profile_skill_commands_by_key", "_unserved_scopes", "_scope_recency", "_watching_scopes",
                 "_left_watch_scopes"):
        monkeypatch.setattr(sc, name, {})
    monkeypatch.setattr(sc, "_unserved_forgotten", False)
    # The other recovery path, for scopes that never had a menu, has its own tests: leave only the owed scans.
    monkeypatch.setattr(sc, "published_scopes_signature", lambda: ())
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at", "_change_backoff"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES",
                        {"skills.changed": vars(server)["_CHANGE_WATCHES"]["skills.changed"]})
    cd.clear_command_catalog_cache()
    st.clear_skills_cache()
    rig = _Rig(tmp_path)
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload=None: rig.notices.append(event))
    listing = st._skill_catalog

    def catalog(**kwargs):
        home = Path(sc._resolve_skill_commands_home())
        rig.tried.append(home)
        if home in rig.broken:
            raise OSError(errno.EIO, "Input/output error")
        return listing(**kwargs)

    monkeypatch.setattr(st, "_skill_catalog", catalog)
    rig.poll()  # the first pass only seeds
    yield rig
    cd.clear_command_catalog_cache()
    st.clear_skills_cache()


def test_each_pass_scans_within_its_budget_and_every_failing_scope_gets_a_turn(rig, monkeypatch):
    """Neither clients asking again nor new failures move a scope's turn: the wait is one trip round."""
    clock = [0.0]
    monkeypatch.setattr(cd, "_SETTLE_BUDGET_S", 0.25)
    monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])
    catalog = st._skill_catalog

    def slow(**kwargs):
        clock[0] += 0.1
        return catalog(**kwargs)

    old = rig.add(12)
    rig.fetch(*old)
    monkeypatch.setattr(st, "_skill_catalog", slow)
    seen: list[Path] = []
    for _ in range(4):
        assert rig.poll() == 0
        assert len(rig.tried) == 3
        seen += rig.tried
        rig.fetch(*reversed(old), *rig.add(1))
    assert sorted(seen) == old
    seen.clear()
    for _ in range(6):
        rig.poll()
        seen += rig.tried
    assert set(seen) == set(rig.homes)

    clock[0] += 1000.0
    monkeypatch.setattr(cd, "_SETTLE_BUDGET_S", 0.0)  # one scan alone overruns it: still one per pass
    rig.poll()
    assert len(rig.tried) == 1


@pytest.mark.parametrize("attached", [True, False])
def test_a_recovery_spread_over_many_passes_sends_two_notices_at_most(rig, monkeypatch, attached):
    monkeypatch.setattr(cd, "_SETTLE_BUDGET_S", 0.0)
    homes = rig.add(9)
    rig.fetch(*homes)
    assert [rig.poll() for _ in range(3)] == [0, 0, 0]
    rig.broken.clear()
    sent = []
    for _ in range(12):
        sent.append(rig.poll())
        if sent[-1] and attached:
            rig.fetch(*homes)
    # The first tells every client; the second, once all had a turn, is for one that missed it.
    assert sent == [1, *[0] * 7, 1, 0, 0, 0]
    assert not cd._OWED_SCOPES
    if attached:
        assert all(rig.menus.values())


@pytest.mark.parametrize("position", ["first", "last"])
def test_one_scope_that_recovers_among_many_failing_ones_is_announced(rig, monkeypatch, position):
    monkeypatch.setattr(cd, "_SETTLE_BUDGET_S", 0.0)
    homes = rig.add(8)
    rig.fetch(*homes)
    back = homes[0 if position == "first" else -1]
    rig.poll()  # "first" was just scanned, so it waits a whole trip
    rig.broken.discard(back)
    sent = []
    for _ in range(24):
        sent.append(rig.poll())
        if sent[-1]:
            rig.fetch(*homes)
    assert sum(sent[:8]) == 1 and not any(sent[8:])
    assert [home for home, shown in rig.menus.items() if shown] == [back]

    # A client answered from a failure after that notice is news again when its own scope recovers.
    rig.broken.discard(homes[3])
    assert sum(rig.poll() for _ in range(8)) == 1


def test_a_good_listing_does_not_settle_a_menu_whose_own_file_read_fails(rig, monkeypatch, caplog):
    """The menu reads each file again after the listing, which may come from a cache."""
    home, = rig.add(1)
    rig.broken.clear()
    (home / "skills" / "help").mkdir()  # taken by a built-in: a real scan logs it
    (home / "skills" / "help" / "SKILL.md").write_text("---\nname: help\ndescription: d\n---\nb\n", encoding="utf-8")
    token = set_hermes_home_override(str(home))
    try:
        assert len(st._skill_catalog(include_hidden=True)) == 2  # warm listing
    finally:
        reset_hermes_home_override(token)
    read, refused = Path.read_text, [True]

    def read_text(path, *args, **kwargs):
        if refused[0] and path.parent.name == "own":
            raise OSError(errno.EMFILE, "Too many open files")
        return read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    rig.fetch(home)
    assert not rig.menus[home]
    published = {name: dict(getattr(sc, name)) for name in (
        "_skill_commands_by_key", "_skill_commands_sig_by_key", "_unserved_scopes", "_profile_skill_commands_by_key")}
    caplog.clear()
    assert [rig.poll() for _ in range(4)] == [0, 0, 0, 0]

    refused[0] = False
    assert rig.poll() == 1
    assert {name: getattr(sc, name) for name in published} == published  # the watcher asked; it is no client
    assert not any("collides" in record.getMessage() for record in caplog.records)
    rig.fetch(home)
    assert rig.menus[home]
    assert [rig.poll() for _ in range(3)] == [0, 0, 0]
