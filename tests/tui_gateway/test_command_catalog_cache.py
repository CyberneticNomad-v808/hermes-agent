"""Stale-while-revalidate caching and change-watcher refresh for ``commands.catalog`` (#166416)."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

import agent.skill_commands as sc
import tools.skills_tool as st
from tests.waiting import wait_until
from tui_gateway import command_discovery as cd
from tui_gateway import server


def _write_skill(skills_dir: Path, name: str) -> None:
    d = skills_dir / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Skill {name}.\n---\n# {name}\n",
        encoding="utf-8",
    )


def _clear_catalog_cache() -> None:
    clear = getattr(cd, "clear_command_catalog_cache", None)
    if clear is not None:
        clear()


def _drain_catalog_refreshes() -> None:
    """Wait for the threads, not ``_CATALOG_INFLIGHT``: a flight leaves that set before it chains its
    retry and notifies clients, so an empty set can still be followed by a broadcast."""
    wait_until(lambda: not any(t.name == "catalog-revalidate" for t in threading.enumerate()),
               timeout=30, what="background catalog refreshes finished")


@pytest.fixture()
def catalog_env(tmp_path, monkeypatch):
    home = tmp_path / "home"
    skills_dir = home / "skills"
    skills_dir.mkdir(parents=True)
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(server, "_hermes_home", str(home))
    monkeypatch.setattr(server, "_served_profile_homes", set())
    monkeypatch.setattr(server, "_cfg_cache", None)
    monkeypatch.setattr(st, "SKILLS_DIR", skills_dir)
    # A scope whose scan failed stays watched for the process: left behind, it is one more row in a later
    # test's published_scopes_signature().
    for name in ("_skill_commands_by_key", "_skill_commands_sig_by_key", "_skill_command_gates_by_key",
                 "_partial_maps", "_profile_skill_commands_by_key", "_unserved_scopes", "_scope_recency",
                 "_watching_scopes", "_left_watch_scopes"):
        monkeypatch.setattr(sc, name, {})
    monkeypatch.setattr(sc, "_unserved_forgotten", False)
    st.clear_skills_cache()
    _clear_catalog_cache()

    events: list[tuple[str, dict | None]] = []
    monkeypatch.setattr(
        server, "_broadcast_global_event", lambda ev, payload=None: events.append((ev, payload))
    )
    yield home, skills_dir, events
    _drain_catalog_refreshes()
    _clear_catalog_cache()


def test_stale_catalog_returns_immediately_and_broadcasts_after_background_rescan(catalog_env, monkeypatch):
    """A previously-seen scope serves its cached palette immediately while rescanning off-request,
    then broadcasts ``skills.changed`` so connected clients refetch the fresh palette."""
    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    clock = [100.0]
    if hasattr(cd, "time"):
        monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"] and "/beta" not in first["skills"]

    _write_skill(skills_dir, "beta")
    clock[0] = 200.0  # past _CATALOG_REVALIDATE_FLOOR_S

    rescan_started = threading.Event()
    release_rescan = threading.Event()
    real_scan = sc.scan_skill_commands

    def gated_scan():
        rescan_started.set()
        assert release_rescan.wait(timeout=2.0), "commands.catalog blocked inline on rescan instead of serving stale"
        return real_scan()

    monkeypatch.setattr(sc, "scan_skill_commands", gated_scan)

    # Must return immediately with the cached palette WITHOUT waiting on gated_scan.
    stale = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in stale["skills"] and "/beta" not in stale["skills"]
    assert rescan_started.wait(timeout=5.0), "stale-while-revalidate did not schedule background rescan"
    assert events == []

    release_rescan.set()
    wait_until(lambda: ("skills.changed", {}) in events, what="skills.changed broadcast after rescan")
    _drain_catalog_refreshes()

    # Client refetches after skills.changed and gets the fresh palette from cache.
    fresh = server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})["result"]
    assert {"/alpha", "/beta"} <= set(fresh["skills"])


def test_unchanged_background_rescan_does_not_broadcast_skills_changed(catalog_env, monkeypatch):
    """Background revalidation that yields the same palette must not fire spurious ``skills.changed`` events."""
    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "steady")

    clock = [100.0]
    if hasattr(cd, "time"):
        monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/steady" in first["skills"]

    rebuilt = threading.Event()
    real_catalog_skills = cd._catalog_skills

    def tracked_catalog_skills(*args, **kwargs):
        try:
            return real_catalog_skills(*args, **kwargs)
        finally:
            rebuilt.set()

    monkeypatch.setattr(cd, "_catalog_skills", tracked_catalog_skills)
    clock[0] = 200.0

    second = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "/steady" in second["skills"]
    assert rebuilt.wait(timeout=5.0), "expected background revalidation to run"
    _drain_catalog_refreshes()
    assert events == []


def test_change_watcher_and_explicit_reload_deliver_fresh_palette(catalog_env, monkeypatch):
    """A ``change_watcher`` ``skills.changed`` tick invalidates the freshness floor so client refetch
    rescans in the background and pushes the updated palette; explicit ``skills.reload`` and in-memory
    plugin reload bypass stale-while-revalidate immediately."""
    from hermes_cli import plugins

    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    monkeypatch.setattr(server, "_change_sigs", {})
    monkeypatch.setattr(server, "_change_checked_at", {})
    monkeypatch.setattr(server, "_change_broadcast_at", {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": server._CHANGE_WATCHES["skills.changed"]})
    server._reset_change_notice_state()

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"]
    server._broadcast_watched_changes(now=0.0)
    assert events == []

    # Disk install detected by change_watcher even within the freshness floor.
    _write_skill(skills_dir, "watcher-added")
    server._broadcast_watched_changes(now=10.0)
    assert events == [("skills.changed", {})]

    # Client refetches immediately: serves cached quickly, background refresh picks up /watcher-added and notifies.
    server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})
    wait_until(lambda: len(events) >= 2, what="refetch rescan notified clients")
    _drain_catalog_refreshes()
    after_watcher = server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})["result"]
    assert "/watcher-added" in after_watcher["skills"]

    # Explicit skills.reload bypasses stale-while-revalidate immediately.
    _write_skill(skills_dir, "reloaded-now")
    reload_resp = server.handle_request({"id": "4", "method": "skills.reload", "params": {}})
    assert "error" not in reload_resp
    after_reload = server.handle_request({"id": "5", "method": "commands.catalog", "params": {}})["result"]
    assert "/reloaded-now" in after_reload["skills"]

    # In-memory plugin reload (discover_plugins(force=True)) bypasses stale-while-revalidate immediately.
    mgr = plugins.get_plugin_manager()
    mgr._plugin_commands["live-plugin-cmd"] = {"description": "Live plugin command", "handler": lambda _a: ""}
    try:
        after_plugin = server.handle_request({"id": "6", "method": "commands.catalog", "params": {}})["result"]
        assert "live-plugin-cmd" in after_plugin["plugin_commands"]
    finally:
        mgr._plugin_commands.pop("live-plugin-cmd", None)


def test_discover_commands_without_on_refresh_rebuilds_stale_synchronously(catalog_env):
    """Callers without ``on_refresh`` (e.g. ``gateway.session_discovery.discover_commands``) must
    rebuild stale entries synchronously instead of serving an unnotified stale palette."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_discovery import discover_commands

    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "initial")
    authority = SimpleNamespace(profile_id=str(home))
    actor = SimpleNamespace(profile_id=str(home), capabilities=["session:read"])

    first = asyncio.run(discover_commands(authority, actor, {}))
    assert "/initial" in first["skills"] and "/added" not in first["canon"]

    _write_skill(skills_dir, "added-skill")
    (home / "config.yaml").write_text(
        "quick_commands:\n  added:\n    type: alias\n    target: help\n", encoding="utf-8"
    )
    refreshed = asyncio.run(discover_commands(authority, actor, {}))
    assert "/added" in refreshed["canon"]
    assert "/added-skill" in refreshed["skills"]
    assert events == []


def test_degraded_refresh_publishes_healthy_sections_retries_quietly_and_recovers(catalog_env):
    """A failing loader on a warm cache must publish newly discovered healthy skills + failure
    diagnostics, retry degraded entries without duplicate ``skills.changed`` events, and recover."""
    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")

    first = server.handle_request({"id": "1", "method": "commands.catalog", "params": {}})["result"]
    assert "/alpha" in first["skills"] and first["warning"] == ""

    # Deep copy check: mutating nested lists on returned command metadata must not poison the cache.
    cmd_with_subs = next(k for k, v in first["commands"].items() if isinstance(v.get("desktop_subcommands"), list))
    first["commands"][cmd_with_subs]["desktop_subcommands"].append("caller-edit")
    clean = server.handle_request({"id": "2", "method": "commands.catalog", "params": {}})["result"]
    assert "caller-edit" not in clean["commands"][cmd_with_subs]["desktop_subcommands"]

    # Break quick_commands and install a healthy new skill while the cache is warm.
    (home / "config.yaml").write_text("quick_commands:\n  typo:\n    type: [alias]\n", encoding="utf-8")
    _write_skill(skills_dir, "after-typo")
    cd.note_skills_changed()

    server.handle_request({"id": "3", "method": "commands.catalog", "params": {}})
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})]

    degraded = server.handle_request({"id": "4", "method": "commands.catalog", "params": {}})["result"]
    assert "quick_commands discovery unavailable" in degraded["warning"]
    assert "/after-typo" in degraded["skills"]
    _drain_catalog_refreshes()
    # Retry while still identically degraded must NOT emit a duplicate skills.changed broadcast.
    assert events == [("skills.changed", {})]

    # Fix quick_commands: next refetch triggers recovery and broadcasts skills.changed once.
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")
    server.handle_request({"id": "5", "method": "commands.catalog", "params": {}})
    _drain_catalog_refreshes()
    assert len(events) == 2

    recovered = server.handle_request({"id": "6", "method": "commands.catalog", "params": {}})["result"]
    assert recovered["warning"] == ""
    assert "/after-typo" in recovered["skills"]


def test_watch_event_during_unchanged_rescan_reaches_clients(catalog_env, monkeypatch):
    """A watcher-driven refetch that joins a scan which already read the old disk state must still
    get a follow-up rescan + ``skills.changed`` once that scan retires equal to the cached palette."""
    _, skills_dir, events = catalog_env
    _write_skill(skills_dir, "first")
    request = {"id": "1", "method": "commands.catalog", "params": {}}
    assert "/first" in server.handle_request(request)["result"]["skills"]
    scanned, release = threading.Event(), threading.Event()
    build = cd._build_command_catalog

    def gated(*args):
        result = build(*args)
        if not release.is_set():
            scanned.set()
            assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(cd, "_build_command_catalog", gated)
    cd.note_skills_changed()
    server.handle_request(request)
    try:
        assert scanned.wait(timeout=5)
        _write_skill(skills_dir, "second")
        cd.note_skills_changed()
        assert "/second" not in server.handle_request(request)["result"]["skills"]  # joined the old flight
    finally:
        release.set()
    wait_until(lambda: bool(events), what="follow-up refresh after overlapping watcher event")
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})]
    assert "/second" in server.handle_request(request)["result"]["skills"]


def test_discover_commands_without_on_refresh_sees_disk_only_install_within_floor(catalog_env):
    """Synchronous discovery has no refresh callback: a skill installed on disk (no config write, no
    watcher tick, nothing republishing a signature) must show on the very next call."""
    import asyncio
    from types import SimpleNamespace
    from gateway.session_discovery import discover_commands

    home, skills_dir, _events = catalog_env
    _write_skill(skills_dir, "initial")
    authority = SimpleNamespace(profile_id=str(home))
    actor = SimpleNamespace(profile_id=str(home), capabilities=["session:read"])
    assert "/initial" in asyncio.run(discover_commands(authority, actor, {}))["skills"]
    _write_skill(skills_dir, "disk-only")
    assert "/disk-only" in asyncio.run(discover_commands(authority, actor, {}))["skills"]


def test_older_background_refresh_does_not_overwrite_newer_plugin_catalog(catalog_env, monkeypatch):
    """A background rebuild that read plugin commands before a reload must not replace the catalog
    a later request already built with the reloaded commands."""
    from hermes_cli import plugins

    _, skills_dir, _events = catalog_env
    _write_skill(skills_dir, "alpha")
    clock = [100.0]
    monkeypatch.setattr(cd.time, "monotonic", lambda: clock[0])
    request = {"id": "1", "method": "commands.catalog", "params": {}}
    assert "live-plugin-cmd" not in server.handle_request(request)["result"]["plugin_commands"]

    mgr = plugins.get_plugin_manager()
    scanned, release = threading.Event(), threading.Event()
    build = cd._build_command_catalog
    calls = []

    def gated(*args):
        calls.append(1)
        result = build(*args)
        if len(calls) == 1:  # the stale background flight: a plugin reload lands mid-scan
            mgr._plugin_commands["live-plugin-cmd"] = {"description": "Live plugin command", "handler": lambda _a: ""}
            scanned.set()
            assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(cd, "_build_command_catalog", gated)
    clock[0] = 200.0
    try:
        server.handle_request(request)  # stale: serve cached, start the gated flight
        assert scanned.wait(timeout=5)
        fresh = server.handle_request(request)["result"]  # plugin tag moved: synchronous rebuild
        assert "live-plugin-cmd" in fresh["plugin_commands"]
        release.set()
        _drain_catalog_refreshes()
        assert "live-plugin-cmd" in server.handle_request(request)["result"]["plugin_commands"]
    finally:
        release.set()
        _drain_catalog_refreshes()
        mgr._plugin_commands.pop("live-plugin-cmd", None)


def _menu(sid=None):
    # The gateway assembles handle_request at runtime.
    params = {"session_id": sid} if sid else {}
    reply = vars(server)["handle_request"]({"id": sid or "1", "method": "commands.catalog", "params": params})
    return set(reply["result"]["skills"])


@pytest.mark.parametrize("failure", ["scan", "signature"])
def test_one_failed_skill_read_after_a_notice_is_retried_in_its_own_profile(catalog_env, monkeypatch, failure):
    """The watcher's notice is spent on the read that failed, so the menu must heal without another
    notice or request, tell clients, and leave the other profile's catalog alone."""
    from hermes_constants import get_hermes_home

    home, skills_dir, events = catalog_env
    other = home.parent / "other"
    monkeypatch.setattr(st, "SKILLS_DIR", st._SKILLS_DIR_AT_IMPORT)  # follow the bound profile, as in production
    _write_skill(skills_dir, "mine")
    _write_skill(other / "skills", "theirs")
    for sid, root in (("A", home), ("B", other)):
        monkeypatch.setitem(server._sessions, sid, {"profile_home": str(root), "cwd": str(root)})
    monkeypatch.setattr(cd, "_CATALOG_RETRY_DELAY_S", 0.0, raising=False)

    assert (_menu("A"), _menu("B")) == ({"/mine"}, {"/theirs"})
    armed, built = [False], []
    build, catalog, signature = cd._build_command_catalog, st._skill_catalog, sc._skill_dirs_signature

    def counted(*args):
        built.append(Path(get_hermes_home()))
        armed[0] = len(built) == 1  # only the notice's own rebuild meets the failure
        try:
            return build(*args)
        finally:
            armed[0] = False

    def spent():
        failed, armed[0] = armed[0], False
        return failed

    def flaky_catalog(**kwargs):
        if failure == "scan" and spent():
            raise OSError("briefly unreadable")
        return catalog(**kwargs)

    monkeypatch.setattr(cd, "_build_command_catalog", counted)
    monkeypatch.setattr(st, "_skill_catalog", flaky_catalog)
    monkeypatch.setattr(sc, "_skill_dirs_signature",
                        lambda: None if failure == "signature" and spent() else signature())
    _write_skill(skills_dir, "late")
    cd.note_skills_changed()
    assert _menu("A") == {"/mine"}  # the one refetch the notice causes
    wait_until(lambda: bool(events), what="clients told once the retry read the new skill")
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})] and built == [home, home]
    assert _menu("A") == {"/mine", "/late"} and _menu("B") == {"/theirs"}


def test_a_skill_read_that_keeps_failing_is_retried_once_per_notice(catalog_env, monkeypatch):
    _home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")
    assert "/alpha" in _menu()
    monkeypatch.setattr(cd, "_CATALOG_RETRY_DELAY_S", 0.0, raising=False)
    built, build = [], cd._build_command_catalog
    monkeypatch.setattr(cd, "_build_command_catalog", lambda *a: built.append(1) or build(*a))

    def broken(**_kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr(st, "_skill_catalog", broken)
    total = 0
    for _notice in range(2):
        cd.note_skills_changed()
        for expected in (2, 1, 1):  # the notice's rebuild and its one retry; later requests get no retry
            total += expected
            assert "/alpha" in _menu()
            wait_until(lambda: len(built) >= total, what="catalog rebuilds")
            _drain_catalog_refreshes()
            assert len(built) == total
    assert events == [("skills.changed", {})]  # only the new warning, once


def test_a_hundred_failing_scopes_each_get_one_retry_despite_cache_eviction(catalog_env, monkeypatch):
    """The catalog cache holds fewer scopes than this: one evicted during its own retry pause must still
    remember that its retry is spent, or the scopes keep evicting and retrying each other forever."""
    from types import SimpleNamespace

    scopes = 100
    assert scopes > cd._MAX_CATALOG_SCOPES
    parked, release, built = [], threading.Event(), []
    build = cd._build_command_catalog

    def pause(_seconds):
        parked.append(1)
        assert release.wait(timeout=30)

    def broken(**_kwargs):
        raise OSError("unreadable")

    monkeypatch.setattr(cd, "time", SimpleNamespace(monotonic=cd.time.monotonic, sleep=pause))
    monkeypatch.setattr(cd, "_build_command_catalog", lambda *a: built.append(1) or build(*a))
    monkeypatch.setattr(st, "_skill_catalog", broken)
    try:
        for n in range(scopes):  # each config loader is its own cache scope
            cd.command_catalog(load_cfg=lambda n=n: {"scope": n}, on_refresh=lambda: None)
        wait_until(lambda: len(parked) == scopes, what="every scope waiting to retry")
        assert len(cd._CATALOG_CACHE) == cd._MAX_CATALOG_SCOPES
        release.set()
        _drain_catalog_refreshes()
        assert (len(built), len(parked)) == (2 * scopes, scopes)
        assert len(cd._CATALOG_CACHE) == cd._MAX_CATALOG_SCOPES
    finally:
        release.set()
        _clear_catalog_cache()  # ends a runaway retry chain


def test_changing_error_text_does_not_loop_but_menu_and_failure_changes_are_announced(catalog_env, monkeypatch):
    """A client refetches on every ``skills.changed``. An error message that differs on each attempt must not
    turn that into a rebuild loop; a new skill, another failing source and recovery must still be announced."""
    from hermes_cli import plugins

    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")
    monkeypatch.setattr(cd, "_CATALOG_RETRY_DELAY_S", 0.0)
    plugin_commands, broken, attempts = plugins.get_plugin_commands, [True], []

    def flaky_commands():
        if broken[0]:
            attempts.append(1)
            raise RuntimeError(f"attempt {len(attempts)}")
        return plugin_commands()

    def catalog():
        reply = vars(server)["handle_request"]({"id": "1", "method": "commands.catalog", "params": {}})
        _drain_catalog_refreshes()  # a refresh still running would announce the next edit before it is counted
        return reply["result"]

    def settle():
        """Refetch once per broadcast, as clients do, until nothing is announced."""
        start = seen = len(events)
        for _ in range(10):
            catalog()
            if len(events) == seen:
                return seen - start
            seen = len(events)
        raise AssertionError("clients and gateway keep refreshing each other")

    monkeypatch.setattr(plugins, "get_plugin_commands", flaky_commands)
    first = catalog()["plugin_discovery_error"]
    assert first.startswith("attempt")
    assert settle() == 0
    assert catalog()["plugin_discovery_error"] != first  # a later fetch still shows the current text

    _write_skill(skills_dir, "late")
    cd.note_skills_changed()
    assert settle() == 1 and "/late" in catalog()["skills"]
    (home / "config.yaml").write_text("quick_commands:\n  typo:\n    type: [alias]\n", encoding="utf-8")
    assert settle() >= 1 and "quick_commands" in catalog()["warning"]
    (home / "config.yaml").write_text("display: {}\n", encoding="utf-8")
    broken[0] = False
    assert settle() >= 1 and catalog()["plugin_discovery_error"] == ""


@pytest.fixture()
def retry_pause(monkeypatch):
    """Hold every retry in its pause: ``parked()`` waits for the next one, ``release()`` lets it go on."""
    from types import SimpleNamespace

    entered, go = threading.Semaphore(0), threading.Semaphore(0)

    def pause(_seconds):
        entered.release()
        assert go.acquire(timeout=30)

    def parked():
        assert entered.acquire(timeout=10), "no retry was scheduled"

    monkeypatch.setattr(cd, "time", SimpleNamespace(monotonic=cd.time.monotonic, sleep=pause))
    yield SimpleNamespace(parked=parked, release=go.release)
    go.release(10)
    _drain_catalog_refreshes()


@pytest.mark.parametrize("route", ["reload", "evict", "evict_healthy_too", "stays_healthy"])
def test_healthy_menu_published_during_a_retry_pause_renews_the_retry(catalog_env, monkeypatch, retry_pause, route):
    """A request that builds a good menu while a retry sleeps starts afresh: if the same config typo is back
    when the retry wakes, that is a new failure with its own retry, and clients showing the good menu are told."""
    home, _skills_dir, events = catalog_env
    other = home.parent / "other"
    _write_skill(other / "skills", "theirs")
    monkeypatch.setitem(server._sessions, "B", {"profile_home": str(other), "cwd": str(other)})
    if route.startswith("evict"):
        monkeypatch.setattr(cd, "_MAX_CATALOG_SCOPES", 1)  # B's menu pushes ours out of the cache

    def quick(name, kind="alias"):
        (home / "config.yaml").write_text(
            f"quick_commands:\n  {name}:\n    type: {kind}\n    target: help\n", encoding="utf-8")

    def menu():
        reply = vars(server)["handle_request"]({"id": "1", "method": "commands.catalog", "params": {}})
        return {"/oldmenu", "/newmenu"} & set(reply["result"]["canon"])

    quick("typo", "[alias]")
    assert menu() == set()
    retry_pause.parked()
    if route.startswith("evict"):
        _menu("B")
    else:
        sc.reload_skills()
    quick("oldmenu")
    assert menu() == {"/oldmenu"}
    if route == "evict_healthy_too":
        _menu("B")
    if route == "stays_healthy":
        retry_pause.release()
        _drain_catalog_refreshes()
        assert events == [("skills.changed", {})]  # for a client still showing the failed menu
        return
    quick("typo", "[alias]")
    retry_pause.release()
    retry_pause.parked()
    wait_until(lambda: len(events) == 1, what="clients told the good menu is gone")
    quick("newmenu")
    retry_pause.release()
    _drain_catalog_refreshes()
    assert len(events) == 2 and menu() == {"/newmenu"}


def test_skill_re_enabled_after_a_healthy_reload_during_a_retry_pause_is_found(catalog_env, monkeypatch, retry_pause):
    """Same for a skill scan that fails, works for one reload, then fails again: nothing on disk moves
    afterwards, so only a renewed retry can bring the re-enabled skill into the menu."""
    home, skills_dir, events = catalog_env
    _write_skill(skills_dir, "alpha")
    _write_skill(skills_dir, "beta")
    scan, catalog, broken, scanning = sc.scan_skill_commands, st._skill_catalog, [False], [False]

    def tracked_scan():
        scanning[0] = True
        try:
            return scan()
        finally:
            scanning[0] = False

    def flaky_catalog(**kwargs):  # only the scan fails, so the previous skills stay listed without a warning
        if broken[0] and scanning[0]:
            raise OSError("briefly unreadable")
        return catalog(**kwargs)

    def enable_beta(enabled):
        (home / "config.yaml").write_text(f"skills:\n  disabled: {'[]' if enabled else '[beta]'}\n", encoding="utf-8")

    monkeypatch.setattr(sc, "scan_skill_commands", tracked_scan)
    monkeypatch.setattr(st, "_skill_catalog", flaky_catalog)
    enable_beta(False)
    assert _menu() == {"/alpha"}
    enable_beta(True)
    broken[0] = True
    cd.note_skills_changed()
    assert _menu() == {"/alpha"}
    retry_pause.parked()

    enable_beta(False)
    broken[0] = False
    sc.reload_skills()
    assert _menu() == {"/alpha"}
    enable_beta(True)
    broken[0] = True
    retry_pause.release()
    retry_pause.parked()
    broken[0] = False
    retry_pause.release()
    _drain_catalog_refreshes()
    assert events == [("skills.changed", {})] and _menu() == {"/alpha", "/beta"}


@pytest.mark.parametrize("surface", ["tui", "classic"])
def test_skills_incomplete_marks_only_menus_served_from_a_failed_read(catalog_env, monkeypatch, surface):
    """An empty menu, or one missing a new install, looks exactly like a healthy one: the served answer says so,
    from the cache too, and stops saying so after a good read. The mark alone is no reason to notify clients."""
    import asyncio
    from types import SimpleNamespace

    from gateway.session_discovery import discover_commands
    from tui_gateway.contracts.registry import METHODS

    home, skills_dir, events = catalog_env
    monkeypatch.setattr(cd, "_CATALOG_RETRY_DELAY_S", 0.0)
    scan, signature, failing = st._skill_catalog, sc._skill_dirs_signature, ["scan"]

    def flaky_scan(**kwargs):
        if kwargs.get("strict") and failing == ["scan"]:
            raise OSError("host cannot read")
        return scan(**kwargs)

    monkeypatch.setattr(st, "_skill_catalog", flaky_scan)
    monkeypatch.setattr(sc, "_skill_dirs_signature", lambda: None if failing == ["signature"] else signature())

    def menu():
        if surface == "tui":
            reply = vars(server)["handle_request"]({"id": "1", "method": "commands.catalog", "params": {}})["result"]
        else:
            reply = asyncio.run(discover_commands(
                SimpleNamespace(profile_id=str(home)),
                SimpleNamespace(profile_id=str(home), capabilities=["session:read"]), {}))
        _drain_catalog_refreshes()
        METHODS["commands.catalog"].result.model_validate(reply)
        # The key is absent, never false or null, on a normal answer.
        assert reply.get("skills_incomplete", True) is True
        return set(reply["skills"]), "skills_incomplete" in reply

    assert menu() == (set(), True)
    failing.clear()
    menu()  # the TUI is still answered from its cache while the good read runs
    assert menu() == (set(), False)

    _write_skill(skills_dir, "alpha")
    cd.note_skills_changed()
    menu()
    assert menu() == ({"/alpha"}, False)
    events.clear()
    failing.append("signature")
    cd.note_skills_changed()
    menu()
    assert [menu(), menu()] == [({"/alpha"}, True)] * 2  # the kept list, then the cached copy of it
    failing.clear()
    cd.note_skills_changed()
    menu()
    assert menu() == ({"/alpha"}, False)
    assert events == []
