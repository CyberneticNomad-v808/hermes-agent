"""Offer-time gates (``environments:`` / ``requires_apps:``) stay live behind the slash-command caches."""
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
