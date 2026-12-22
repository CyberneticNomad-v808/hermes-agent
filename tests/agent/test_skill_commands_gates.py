"""Offer-time gates (``environments:`` / ``requires_apps:``) stay live behind the slash-command caches."""
import contextlib
from pathlib import Path

import pytest


@pytest.fixture
def gated_home(tmp_path):
    """A profile with one plain and one Kanban-only skill, on disk and from a plugin."""
    import agent.skill_commands as sc
    import tools.skills_tool as st
    from hermes_cli import plugins
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    home = tmp_path / "home"
    plugin = home / "plugins" / "demo"
    for base in (home / "skills", plugin / "skills"):
        for name, gate in (("plain", ""), ("board", "environments: [kanban]\n"), ("needs-app", "requires_apps: [demo-app]\n")):
            (base / name).mkdir(parents=True)
            (base / name / "SKILL.md").write_text(
                f"---\nname: {name}\ndescription: {name} skill\n{gate}---\nbody\n", encoding="utf-8")
    (plugin / "plugin.yaml").write_text("name: demo\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(
        "from pathlib import Path\ndef register(ctx):\n"
        "    for d in sorted((Path(__file__).parent / 'skills').iterdir()):\n"
        "        ctx.register_skill(d.name, d / 'SKILL.md')\n", encoding="utf-8")

    def set_kanban(on):
        pending = home / "pending.yaml"
        pending.write_text(
            f"plugins:\n  enabled: [demo]\ntoolsets: {'[kanban]' if on else '[]'}\n", encoding="utf-8")
        pending.replace(home / "config.yaml")

    set_kanban(False)
    token = set_hermes_home_override(home)
    plugins._reset_plugin_managers_for_tests()
    st.clear_skills_cache()
    sc.invalidate_plugin_skill_commands()
    try:
        yield set_kanban
    finally:
        plugins._reset_plugin_managers_for_tests()
        st.clear_skills_cache()
        sc.invalidate_plugin_skill_commands()
        reset_hermes_home_override(token)


PLAIN = {"/plain", "/demo:plain"}
BOARD = {"/board", "/demo:board"}
APP = {"/needs-app", "/demo:needs-app"}


@pytest.mark.parametrize("first", [False, True])
def test_kanban_toggle_reaches_disk_and_plugin_commands_without_reload(gated_home, monkeypatch, first):
    import agent.skill_commands as sc

    parses = []
    real_parse = sc._scan_skill_md
    monkeypatch.setattr(sc, "_scan_skill_md", lambda path, *a: parses.append(path) or real_parse(path, *a))
    for on in (first, not first, first):
        gated_home(on)
        assert set(sc.get_interactive_skill_commands()) == PLAIN | (BOARD if on else set())
        assert set(sc.get_skill_commands()) == {"/plain"} | ({"/board"} if on else set())
        assert (sc.resolve_skill_command_key("demo:board", interactive=True) is not None) is on
    assert len(parses) == 3  # a flipped verdict re-selects from the parsed files, it does not re-read them

    # An unchanged verdict keeps serving both published maps.
    monkeypatch.setattr(sc, "scan_skill_commands", lambda **_: pytest.fail("rescanned disk skills"))
    monkeypatch.setattr(sc, "_scan_plugin_skill_commands", lambda *_: pytest.fail("rescanned plugin skills"))
    assert sc.get_skill_commands() is sc.get_skill_commands()
    assert set(sc.get_interactive_skill_commands()) == PLAIN | (BOARD if first else set())


def test_app_becoming_available_or_missing_reaches_both_command_maps(gated_home, monkeypatch):
    import agent.skill_commands as sc
    import tools.skills_tool as st

    ready = [False]
    monkeypatch.setattr(st, "skill_matches_apps", lambda fm: not fm.get("requires_apps") or ready[0])
    for state in (False, True, False):
        ready[0] = state
        assert set(sc.get_interactive_skill_commands()) == PLAIN | (APP if state else set())


def test_failed_rescan_keeps_the_commands_and_the_next_lookup_recovers(gated_home, monkeypatch):
    """A scan that could not read the catalog (or a plugin's file) is no answer: it is never published."""
    import agent.skill_commands as sc
    import tools.skills_tool as st

    real_catalog, broken = st._skill_catalog, [True]

    def catalog(**kwargs):
        if broken[0]:
            raise OSError("skills directory briefly unreadable")
        return real_catalog(**kwargs)

    monkeypatch.setattr(st, "_skill_catalog", catalog)
    assert sc.get_skill_commands() == {}  # the very first scan fails
    broken[0] = False
    assert set(sc.get_interactive_skill_commands()) == PLAIN

    real_read = Path.read_text

    def read_text(path, *args, **kwargs):
        if broken[0] and path.name == "SKILL.md":
            raise OSError("briefly unreadable")
        return real_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    broken[0] = True
    gated_home(True)
    assert "/plain" in sc.get_skill_commands()
    assert "/demo:plain" in sc.get_plugin_skill_commands()
    broken[0] = False
    assert set(sc.get_interactive_skill_commands()) == PLAIN | BOARD


def test_one_unreadable_gate_hides_only_its_own_skill_and_recovers(gated_home, monkeypatch):
    import agent.skill_commands as sc
    import tools.skills_tool as st

    state = ["ready"]

    def matches_apps(frontmatter):
        if frontmatter.get("requires_apps") and state[0] == "broken":
            raise ValueError("app folder name cannot be ordered")
        return True

    monkeypatch.setattr(st, "skill_matches_apps", matches_apps)
    assert set(sc.get_interactive_skill_commands()) == PLAIN | APP
    st.clear_skills_cache()  # the catalog's TTL ran out
    state[0] = "broken"
    assert set(sc.get_interactive_skill_commands()) == PLAIN
    assert {s["name"] for s in st.find_all_skills()} == {"plain"}
    state[0] = "ready"
    assert set(sc.get_interactive_skill_commands()) == PLAIN | APP
    assert {s["name"] for s in st.find_all_skills()} == {"plain", "needs-app"}


@pytest.fixture
def skills_watch(monkeypatch):
    """The gateway's real change watcher, polling ``skills.changed`` only: ``polled(now)`` -> events sent."""
    import agent.skill_commands as sc
    from tui_gateway import server
    watcher = vars(server)  # watcher functions are assembled at runtime

    events = []
    # Only this test's menus are open: another profile's gate flipping would send the event for them.
    for name in ("_skill_commands_by_key", "_skill_commands_sig_by_key", "_skill_command_gates_by_key",
                 "_partial_maps", "_unserved_scopes", "_scope_recency", "_watching_scopes", "_left_watch_scopes"):
        monkeypatch.setattr(sc, name, {}, raising=False)
    monkeypatch.setattr(sc, "_unserved_forgotten", False, raising=False)
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at", "_change_backoff"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_CHANGE_WATCHES", {"skills.changed": watcher["_CHANGE_WATCHES"]["skills.changed"]})
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload=None: events.append(event))

    def polled(now):
        events.clear()
        watcher["_broadcast_watched_changes"](now=now)
        return list(events)

    return polled


def test_an_offer_flip_notifies_open_slash_menus_once(gated_home, monkeypatch, skills_watch):
    """The change watcher sees a verdict move with no file changing, for disk and plugin skills, whether
    or not a dispatch already re-selected the map; publishing the map itself is not a change."""
    import agent.skill_commands as sc
    import tools.skills_tool as st
    from tui_gateway import server

    polled, ready = skills_watch, [False]
    monkeypatch.setattr(st, "skill_matches_apps", lambda fm: not fm.get("requires_apps") or ready[0])

    assert polled(0.0) == []
    sc.get_interactive_skill_commands()
    assert polled(100.0) == []  # new gates, same verdicts
    ready[0] = True
    assert sc.resolve_skill_command_key("needs-app") == "/needs-app"  # dispatch re-selected first
    assert polled(200.0) == ["skills.changed"]
    sc.get_interactive_skill_commands()
    assert polled(300.0) == []
    ready[0] = False
    assert polled(400.0) == ["skills.changed"]  # nobody looked anything up
    sc.get_interactive_skill_commands()

    # A flip between a client's first catalog and the watcher's first sight of its gates.
    vars(server)["_change_sigs"]["skills.changed"] = ()
    ready[0] = True
    assert polled(500.0) == ["skills.changed"]


@pytest.mark.parametrize("stale_first", [True, False])
def test_a_current_menu_does_not_hide_a_stale_one_at_the_first_poll(gated_home, monkeypatch, skills_watch, stale_first):
    """Two menus of one profile built on either side of a flip, before the watcher first saw the gate."""
    import agent.skill_commands as sc
    import tools.skills_tool as st

    ready = [False]
    monkeypatch.setattr(st, "skill_matches_apps", lambda fm: not fm.get("requires_apps") or ready[0])
    assert skills_watch(0.0) == []
    for platform, offered in (("cli", False), ("telegram", True)):
        ready[0] = offered
        monkeypatch.setenv("HERMES_PLATFORM", platform)
        assert ("/needs-app" in sc.get_skill_commands()) is offered
    ready[0] = stale_first  # which of the two is out of date now
    assert skills_watch(100.0) == ["skills.changed"]
    assert skills_watch(200.0) == []  # said once, though the stale menu was never fetched again


@pytest.mark.parametrize("reload", [False, True], ids=["first-scan", "reload"])
@pytest.mark.parametrize("polled_while_unreadable", [True, False])
def test_a_scope_whose_scan_failed_hears_when_its_skills_are_back(
    gated_home, monkeypatch, skills_watch, tmp_path, reload, polled_while_unreadable,
):
    """The client holds the empty list it was given, so recovery must be announced although no file moved."""
    import agent.skill_commands as sc
    import tools.skills_tool as st
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    real_roots, home, broken = st.skill_search_dirs, sc._resolve_skill_commands_home(), [False]

    def roots():
        if broken[0] and sc._resolve_skill_commands_home() == home:
            raise PermissionError("mount briefly gone")
        return real_roots()

    monkeypatch.setattr(st, "skill_search_dirs", roots)

    def poll(now):  # the gateway was launched in another profile
        token = set_hermes_home_override(tmp_path / "launch")
        try:
            return skills_watch(now)
        finally:
            reset_hermes_home_override(token)

    if reload:
        assert "/plain" in sc.get_skill_commands()
    assert poll(0.0) == []
    broken[0] = True
    if reload:
        sc.reload_skills()
    assert sc.get_skill_commands() == {}
    if polled_while_unreadable:
        poll(100.0)
    broken[0] = False
    assert poll(200.0) == ["skills.changed"]
    assert poll(300.0) == []  # nobody refetched: not repeated
    assert "/plain" in sc.get_skill_commands()
    poll(400.0)
    assert poll(500.0) == []


@pytest.mark.parametrize("when", ["menu_loaded", "first_menu", "first_tick"])
def test_a_menu_read_while_descriptors_ran_out_is_corrected_once(gated_home, monkeypatch, skills_watch, when):
    """The CLI's catalog request has no retry of its own: a menu answered while the host refused reads keeps
    the previous list, and one notice follows once the same, unmoved files can be read."""
    import errno

    import agent.skill_commands as sc
    from tui_gateway import command_discovery as cd

    cd.clear_command_catalog_cache()
    read, broken = Path.read_text, [False]

    def read_text(path, *a, **kw):
        if broken[0] and path.name == "SKILL.md":
            raise OSError(errno.EMFILE, "Too many open files")
        return read(path, *a, **kw)

    monkeypatch.setattr(Path, "read_text", read_text)
    skills = Path(sc._resolve_skill_commands_home()) / "skills"

    def menu():
        return {"/plain", "/late"} & set(cd.command_catalog(load_cfg=dict)["skills"])

    def install():
        (skills / "late").mkdir()
        (skills / "late" / "SKILL.md").write_text("---\nname: late\ndescription: d\n---\nb\n", encoding="utf-8")

    now = iter(range(100, 10_000, 100))
    said = lambda: len(skills_watch(float(next(now))))
    if when == "menu_loaded":
        assert menu() == {"/plain"}
        said()
        install()
        assert said() == 1
    elif when == "first_menu":
        said()
        install()
    else:
        install()
    broken[0] = True
    held = {"/plain"} if when == "menu_loaded" else set()
    for _ in range(3):  # the user keeps typing through the outage; it is announced at most once
        assert menu() == held
        assert said() <= (when == "first_menu")
        when = "" if when == "first_menu" else when
    broken[0] = False
    assert [said(), said()] == [1, 0]
    assert menu() == {"/plain", "/late"}


def _fetch_menu(monkeypatch, platform=None):
    """One surface looks its slash menu up; only the lookup runs under *platform*, never the watcher."""
    import agent.skill_commands as sc
    with monkeypatch.context() as scoped:
        scoped.setenv("HERMES_PLATFORM", platform or "")
        return set(sc.get_skill_commands())


@contextlib.contextmanager
def _in_home(home):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


@pytest.fixture
def launched_elsewhere(skills_watch, tmp_path):
    """The same poll in a gateway launched from another profile: the launch profile's own files are always
    watched, so only there does a menu's profile become new to the watcher."""
    def polled(now):
        with _in_home(tmp_path / "launch"):
            return skills_watch(now)
    return polled


def _install(home, name):
    (home / "skills" / name).mkdir(parents=True)
    (home / "skills" / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: d\n---\nbody\n", encoding="utf-8")


@pytest.mark.parametrize("stale,current", [(None, "telegram"), ("telegram", None)])
def test_a_current_menu_does_not_hide_an_install_from_a_stale_one(
    gated_home, monkeypatch, launched_elsewhere, tmp_path, stale, current,
):
    """Telegram rebuilding its menu after an install must not leave an open TUI on the old one."""
    assert launched_elsewhere(0.0) == []
    assert "/late" not in _fetch_menu(monkeypatch, stale)
    _install(tmp_path / "home", "late")
    assert "/late" in _fetch_menu(monkeypatch, current)
    assert launched_elsewhere(100.0) == ["skills.changed"]
    assert launched_elsewhere(200.0) == launched_elsewhere(300.0) == []  # said once, though nobody refetched
    assert "/late" in _fetch_menu(monkeypatch, stale)
    assert launched_elsewhere(400.0) == []


def test_menus_that_differ_only_by_platform_or_profile_are_not_stale(gated_home, monkeypatch, launched_elsewhere, tmp_path):
    config = tmp_path / "home" / "config.yaml"
    config.write_text("skills:\n  platform_disabled:\n    telegram: [plain]\n", encoding="utf-8")
    assert launched_elsewhere(0.0) == []
    assert _fetch_menu(monkeypatch) == {"/plain"}
    assert _fetch_menu(monkeypatch, "telegram") == set()
    _install(tmp_path / "other", "elsewhere")
    with _in_home(tmp_path / "other"):
        assert _fetch_menu(monkeypatch) == {"/elsewhere"}
    assert launched_elsewhere(100.0) == []


def test_a_menu_nobody_refetches_is_announced_once_across_watch_list_churn(gated_home, monkeypatch, launched_elsewhere, tmp_path):
    """A scope pushed off the bounded watch list and back must not announce the same old map each time,
    but a change made while it was away still counts."""
    import agent.skill_commands as sc

    monkeypatch.setattr(sc, "_MAX_WATCHED_SCOPES", 1)
    home = tmp_path / "home"

    def leave_and_return(now, while_away=lambda: None):
        with _in_home(tmp_path / "other"):
            _fetch_menu(monkeypatch)
        sent = launched_elsewhere(now)
        while_away()
        _fetch_menu(monkeypatch)
        return sent + launched_elsewhere(now + 100.0)

    assert launched_elsewhere(0.0) == []
    _fetch_menu(monkeypatch, "telegram")  # never looked up again
    _install(home, "late")
    _fetch_menu(monkeypatch)
    assert launched_elsewhere(100.0) == ["skills.changed"]
    assert leave_and_return(200.0) == []
    assert leave_and_return(400.0) == []
    assert leave_and_return(600.0, lambda: _install(home, "later")) == ["skills.changed"]
    assert leave_and_return(800.0) == []

    monkeypatch.setattr(sc, "_MAX_CACHED_SCOPES", 1)  # the maps themselves are dropped: so is the record
    leave_and_return(1000.0)
    assert set(sc._left_watch_scopes) <= {key[1:] for key in sc._skill_commands_sig_by_key}


@pytest.mark.parametrize("scopes", [32, 33, 65, 100])
def test_scopes_that_keep_failing_do_not_announce_each_other_forever(
    gated_home, monkeypatch, launched_elsewhere, tmp_path, scopes,
):
    """Every notice makes every client refetch, which reorders the bounded watch list (and past the cap evicts
    failed scopes). That alone must not look like news; files that move, and a later failure, still do."""
    import tools.skills_tool as st

    homes = [tmp_path / f"p{i:03}" for i in range(scopes)]
    for home in homes:
        _install(home, "own")
    real_catalog, broken, clock = st._skill_catalog, [True], [0.0]

    def catalog(**kwargs):
        if broken[0]:
            raise OSError("catalog unreadable")
        return real_catalog(**kwargs)

    monkeypatch.setattr(st, "_skill_catalog", catalog)

    def refetch(order):
        found = []
        for home in order:
            with _in_home(home):
                found.append("/own" in _fetch_menu(monkeypatch))
        return found

    def settle(passes=8):
        """Poll; every notice is answered by every client, in the opposite order to last time."""
        notices = []
        for _ in range(passes):
            clock[0] += 100.0
            sent = launched_elsewhere(clock[0])
            notices.append(len(sent))
            if sent:
                homes.reverse()
                refetch(homes)
        assert not any(notices[-3:]), notices
        return sum(notices)

    assert launched_elsewhere(0.0) == []
    assert not any(refetch(homes))
    assert 1 <= settle() <= 3

    broken[0] = False
    _install(homes[-1], "repair")  # the most recently used scope, so it is on the watch list
    assert 1 <= settle() <= 3
    assert all(refetch(homes))
    settle()

    # The same files fail again after a good answer: a new failure, not the one already announced.
    if scopes <= 64:
        import agent.skill_commands as sc
        broken[0] = True
        with _in_home(homes[-1]):
            sc.reload_skills()
        assert settle() >= 1


@pytest.mark.parametrize("disabled", [False, True])
@pytest.mark.parametrize("where", ["file", "folder"])
@pytest.mark.parametrize("code", ["EIO", "ESTALE"])
def test_one_skill_the_disk_cannot_read_hides_only_itself(gated_home, monkeypatch, code, where, disabled):
    """A bad block or a stale share handle under one skill may be permanent: every other skill stays in the
    menu, and later installs still reach it."""
    import errno
    import os

    import agent.skill_commands as sc
    from tools import skills_tool as st

    home = Path(sc._resolve_skill_commands_home())
    if disabled:
        with (home / "config.yaml").open("a", encoding="utf-8") as config:
            config.write("skills:\n  disabled: [bad]\n")

    def install(name):
        (home / "skills" / name).mkdir()
        (home / "skills" / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\nb\n", encoding="utf-8")

    install("bad")
    bad = home / "skills" / "bad"
    target, owner, name = (bad / "SKILL.md", Path, "read_text") if where == "file" else (bad, os, "scandir")
    real = getattr(owner, name)

    def refusing(path=".", *a, **kw):
        if str(path) == str(target):
            raise OSError(getattr(errno, code, errno.EIO), "injected", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(owner, name, refusing)
    ours = {"/plain", "/bad", "/late"}
    assert ours & set(sc.get_skill_commands()) == {"/plain"}
    install("late")
    assert ours & set(sc.get_skill_commands()) == {"/plain", "/late"}
    assert {"plain", "late"} <= {s["name"] for s in st.find_all_skills()}


@pytest.mark.parametrize("code", ["EIO", "ESTALE", "EMFILE"])
def test_a_skills_root_that_cannot_be_listed_keeps_the_menu(gated_home, monkeypatch, code):
    """No answer about the whole root is not an empty root."""
    import errno
    import os

    import agent.skill_commands as sc
    from tools import skills_tool as st

    root, real, broken = Path(sc._resolve_skill_commands_home()) / "skills", os.scandir, [False]

    def scandir(path="."):
        if broken[0] and str(path) == str(root):
            raise OSError(getattr(errno, code, errno.EIO), "injected", str(path))
        return real(path)

    monkeypatch.setattr(os, "scandir", scandir)
    assert "/plain" in sc.get_skill_commands()
    broken[0] = True
    st.clear_skills_cache()
    with pytest.raises(OSError, match="injected"):
        st._skill_catalog(include_hidden=True, strict=True)
    assert "/plain" in sc.scan_skill_commands()
    st.find_all_skills()  # a short listing is shown, never kept
    broken[0] = False
    assert "plain" in {s["name"] for s in st.find_all_skills()}


@pytest.mark.parametrize("fault", ["lasting", "scan_only"])
@pytest.mark.parametrize("warm", [False, True])
@pytest.mark.parametrize("code", ["EIO", "ESTALE"])
@pytest.mark.parametrize("lost", ["local", "external", "project"])
def test_one_lost_skills_root_hides_only_its_own_skills(
        gated_home, monkeypatch, tmp_path, skills_watch, lost, code, warm, fault):
    """A share behind one skills root goes away, perhaps for good: the other roots' skills, new ones too, stay
    in the menu, and its own return with one notice, even if only the scan (not the signature) saw the fault."""
    import errno
    import os
    import sys

    import agent.skill_commands as sc
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from tools import skills_tool as st
    from tui_gateway import command_discovery as cd

    home, repo = Path(sc._resolve_skill_commands_home()), tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    roots = {"local": home / "skills", "external": tmp_path / "ext", "project": repo / ".hermes" / "skills"}

    def install(root, name):
        (roots[root] / name).mkdir(parents=True)
        (roots[root] / name / "SKILL.md").write_text(
            f"---\nname: {name}\ndescription: d\n---\nb\n", encoding="utf-8")

    for root in roots:
        install(root, f"in-{root}")
        install(root, f"off-{root}")
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"skills:\n  disabled: [off-local, off-external, off-project]\n"
                     f"  external_dirs: ['{roots['external']}']\n  trusted_project_dirs: ['{repo}']\n")
    real, broken = os.scandir, [False]

    def scandir(path="."):
        signing = sys._getframe(1).f_code.co_name == "_walk_dir_tree_signature"
        if broken[0] and str(path) == str(roots[lost]) and not (signing and fault == "scan_only"):
            raise OSError(getattr(errno, code, errno.EIO), "injected", str(path))
        return real(path)

    def menu():
        return {n[1:] for n in cd.command_catalog(load_cfg=dict)["skills"] if n.startswith(("/in-", "/off-", "/late-"))}

    now = iter(range(100, 10_000, 100))
    said = lambda: len(skills_watch(float(next(now))))
    monkeypatch.setattr(os, "scandir", scandir)
    cd.clear_command_catalog_cache()
    everything, healthy = {f"in-{root}" for root in roots}, {f"in-{root}" for root in roots if root != lost}
    token = set_session_cwd(str(repo))
    try:
        said()
        if warm:
            assert menu() == everything
            said()
        broken[0] = True
        st.clear_skills_cache()  # rows listed moments ago would rightly still be served
        for root in roots:
            if root != lost:
                install(root, f"late-{root}")
                healthy.add(f"late-{root}")
        said()
        cd.note_skills_changed()  # the client asks again
        assert menu() == healthy
        assert set(sc.scan_skill_commands()) >= {f"/{name}" for name in healthy}
        said()
        assert [said(), said()] == [0, 0]
        broken[0] = False
        assert [said(), said()] == [1, 0]
        assert menu() == everything | healthy
    finally:
        reset_session_cwd(token)


def test_an_external_root_that_could_not_be_checked_is_not_forgotten(gated_home, monkeypatch, tmp_path, skills_watch):
    """The share is away when its folder is first looked up: that is no verdict that the folder is missing."""
    import errno
    import os

    import agent.skill_commands as sc

    ext, home = tmp_path / "ext", Path(sc._resolve_skill_commands_home())
    (ext / "shared").mkdir(parents=True)
    (ext / "shared" / "SKILL.md").write_text("---\nname: shared\ndescription: d\n---\nb\n", encoding="utf-8")
    real, broken = os.stat, [True]

    def failing(path, *a, **kw):
        if broken[0] and str(path) == str(ext):
            raise OSError(errno.EIO, "injected", str(path))
        return real(path, *a, **kw)

    monkeypatch.setattr(os, "stat", failing)
    with (home / "config.yaml").open("a", encoding="utf-8") as config:
        config.write(f"skills:\n  external_dirs: ['{ext}']\n")
    ours = {"/plain", "/shared"}
    assert ours & set(sc.get_skill_commands()) == {"/plain"}
    skills_watch(100.0)
    broken[0] = False
    assert [skills_watch(200.0), skills_watch(300.0)] == [["skills.changed"], []]
    assert ours & set(sc.get_skill_commands()) == ours
