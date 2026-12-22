"""Shared slash discovery data; no server import or session execution runtime.

Transport wrappers own authentication and profile binding before calling these
builders. Keep the legacy catalog and completion semantics identical here.
"""
import contextlib
from dataclasses import dataclass, replace
from importlib import import_module
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_TUI_HIDDEN: frozenset[str] = frozenset({"sethome", "set-home", "approve", "deny"})

_TUI_EXTRA: list[tuple[str, str, str]] = [
    ("/logs", "Show recent gateway log lines", "TUI"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]", "TUI"),
]

_SLASH_EXTRAS = [
    ("/logs", "Show recent gateway log lines"),
    ("/mouse", "Set mouse tracking preset [on|off|toggle|wheel|buttons|all]")]


def _item(text: str, meta: str, display: str | None = None) -> dict:
    return {"text": text, "display": display if display is not None else text, "meta": meta}


def _skill_usage_lookup():
    """``(usage, origin)`` callables for the skill catalog: activity count (use + view + patch) and
    "hub" / "bundled" / "local" (``/api/skills`` ``provenance``, "local" spelled "agent"). Failure → 0 / "local"."""
    try:
        from tools.skill_usage import (
            _read_bundled_names, _read_hub_installed_names, activity_count, load_usage)
        records, bundled, hub = load_usage(), _read_bundled_names(), _read_hub_installed_names()
    except Exception as e:
        logger.debug("skill usage lookup unavailable: %s", e)
        return (lambda _name: 0), (lambda _name: "local")

    def usage(name: str) -> int:
        with contextlib.suppress(Exception):
            return activity_count(records.get(name) or {})
        return 0

    def origin(name: str) -> str:
        return "hub" if name in hub else "bundled" if name in bundled else "local"
    return usage, origin


_SLASH_COMPLETION_LIMIT = 30


def _rank_slash_completions(items: list[dict], usage, origin_of, *, browsing: bool, score_of=None,
                            registry_command_names: frozenset[str] | None = None) -> list[dict]:
    """Registry commands keep their order; only skills reorder: fuzzy ``score_of`` first, then most-used, then
    A-Z. The limit is spent PER KIND (a flat cut on a large install offered no skill at all). ``browsing``
    (bare ``/``) drops never-used bundled skills as noise; a typed query is SEARCHING — nothing pruned, only reordered.
    While browsing, only names in ``registry_command_names`` (default ``GATEWAY_KNOWN_COMMANDS``) skip the cap:
    plugin-registered commands are also ``kind != "skill"`` but unbounded, so they stay capped like skills."""
    def name_of(item: dict) -> str:
        return str(item.get("text", "")).strip().lstrip("/").lower()
    commands = [item for item in items if item.get("kind") != "skill"]
    skills = [item for item in items if item.get("kind") == "skill"]
    if browsing:
        skills = [item for item in skills if origin_of(name_of(item)) != "bundled" or usage(name_of(item)) > 0]
    skills.sort(key=lambda item: (
        *(() if score_of is None else (score_of(item),)), -usage(name_of(item)), name_of(item)))
    if browsing:
        if registry_command_names is None:
            from hermes_cli.commands import GATEWAY_KNOWN_COMMANDS
            registry_command_names = GATEWAY_KNOWN_COMMANDS
        fixed = [c for c in commands if name_of(c) in registry_command_names]
        other = [c for c in commands if name_of(c) not in registry_command_names]
        ranked_commands = fixed + other[:_SLASH_COMPLETION_LIMIT]
    else:
        ranked_commands = commands[:_SLASH_COMPLETION_LIMIT]
    return ranked_commands + skills[:_SLASH_COMPLETION_LIMIT]


_DETAILS_SECTIONS = ("thinking", "tools", "subagents", "activity")
_DETAILS_MODES = ("hidden", "collapsed", "expanded")


def _details_root_meta(candidate: str) -> str:
    if candidate in _DETAILS_SECTIONS:
        return "section override"
    return "cycle global mode" if candidate == "cycle" else "global mode"


def _details_completions(text: str, command: str = "/verbose details") -> list[dict] | None:
    """Argument completions for ``/verbose details [section] [mode]``; None when ``text`` is not that command."""
    if not text.lower().startswith(command):
        return None
    head = text[len(command):]
    if head and not head.startswith(" "):
        return None
    body = head.removeprefix(" ")
    parts = body.split()
    trailing = text.endswith(" ")
    root_candidates = (*_DETAILS_MODES, "cycle", *_DETAILS_SECTIONS)
    if not body or (not parts and trailing):
        lead = "" if trailing else " "
        return [_item(f"{lead}{c}", _details_root_meta(c)) for c in root_candidates]
    if len(parts) == 1 and not trailing:
        prefix = parts[0].lower()
        return [_item(c, _details_root_meta(c)) for c in root_candidates if c.startswith(prefix) and c != prefix]
    section = parts[0].lower() if parts else ""
    if section not in _DETAILS_SECTIONS:
        return []

    def section_meta(candidate: str) -> str:
        return f"clear {section} override" if candidate == "reset" else f"set {section}"
    mode_candidates = (*_DETAILS_MODES, "reset")
    if len(parts) == 1:  # trailing space after the section
        return [_item(c, section_meta(c)) for c in mode_candidates]
    if len(parts) == 2 and not trailing:
        prefix = parts[1].lower()
        return [_item(c, section_meta(c)) for c in mode_candidates if c.startswith(prefix) and c != prefix]
    return []


# `/verbose` modes only the TUI runs (Ink's /details and /density); the registry's subcommands are the CLI's too.
_TUI_VERBOSE_MODES = (("details", "Control agent detail visibility"), ("density", "Toggle compact display mode"))


def _tui_verbose_mode_completions(text: str) -> list[dict]:
    """``/verbose <partial>`` completions for the TUI-only modes (empty for any other text)."""
    head, sep, partial = text.partition(" ")
    if head.lower() != "/verbose" or not sep or " " in partial:
        return []
    word = partial.lower()
    return [{**_item(name, meta), "kind": "command"} for name, meta in _TUI_VERBOSE_MODES
            if name.startswith(word) and name != word]


class _Catalog:
    """Accumulator for commands.catalog: ``pairs`` (every [key, desc]), ``canon`` (lowercase
    key/alias → canonical key), ``commands`` (key → desktop meta) and ordered categories."""

    def __init__(self) -> None:
        self.pairs: list[list[str]] = []
        self.canon: dict[str, str] = {}
        self.commands: dict[str, dict[str, str | None]] = {}
        self.cat_map: dict[str, list[list[str]]] = {}  # insertion order = category order
        self.plugin_commands: dict[str, str] = {}  # every plugin command, also those a display row hides
        self.plugin_busy_commands: list[str] = []

    def add(self, key: str, desc: str, cat: str) -> None:
        self.canon[key.lower()] = key
        self.pairs.append([key, desc])
        self.cat_map.setdefault(cat, []).append([key, desc])


def _catalog_registry(cat: _Catalog, module_loader) -> None:
    commands = module_loader("hermes_cli.commands")
    verdict = module_loader("gateway.session_commands").command_verdict
    for cmd in commands.COMMAND_REGISTRY:
        # ``slash_exec``: the shared gateway's slash.exec runs the bare command for a local session. A
        # client offers a registry command only when it runs it itself or this is true (Ink: completion).
        meta = {**commands.command_desktop_meta(cmd), "slash_exec": verdict(cmd.name) != "refused"}
        cat.commands.update({f"/{key}": dict(meta) for key in (cmd.name, *cmd.aliases)})
        if cmd.name in _TUI_HIDDEN or cmd.gateway_only:
            continue
        cat.add(f"/{cmd.name}", commands._build_description(cmd), cmd.category)
        for a in cmd.aliases:
            cat.canon[f"/{a}".lower()] = f"/{cmd.name}"
    for name, desc, category in _TUI_EXTRA:
        # Registry command/alias wins over a colliding TUI extra (e.g. /compact).
        if name.lower() not in cat.canon:
            cat.add(name, desc, category)


def _catalog_quick_commands(cat: _Catalog, load_cfg) -> None:
    qcmds = load_cfg().get("quick_commands", {}) or {}
    if not (isinstance(qcmds, dict) and qcmds):
        return
    cat.cat_map.setdefault("User commands", [])  # category exists even when every entry is malformed
    for qname, qc in sorted(qcmds.items()):
        if not isinstance(qc, dict):
            continue
        qtype = qc.get("type", "")
        default_desc = {"exec": f"exec: {qc.get('command', '')}", "alias": f"alias → {qc.get('target', '')}"}
        desc = str(qc.get("description") or default_desc.get(qtype, qtype or "quick command"))
        cat.add(f"/{qname}", desc, "User commands")


def _catalog_plugin_commands(cat: _Catalog, module_loader) -> None:
    plugin_cmds = module_loader("hermes_cli.plugins").get_plugin_commands() or {}
    if plugin_cmds:
        cat.cat_map.setdefault("Plugin commands", [])
    for pname, info in sorted(plugin_cmds.items()):
        key = f"/{pname}"
        if not isinstance(info, dict):
            continue
        cat.plugin_commands[pname] = str(info.get("description") or "Plugin command")
        if info.get("busy_policy") == "dispatch":  # register_command: a client runs it mid-turn
            cat.plugin_busy_commands.append(pname)
        if key.lower() in cat.canon:
            continue
        cat.add(key, cat.plugin_commands[pname], "Plugin commands")
        mode = info.get("argument_mode")
        if mode not in {"options", "text", "mixed"}:
            mode = "text" if str(info.get("args_hint") or "").strip() else None
        cat.commands[key] = {"argument_mode": mode, "desktop": None}


def _catalog_skills(cat: _Catalog, skills: dict[str, dict], module_loader) -> None:
    """Append skill pairs and fill ``skills`` = ``{key: {usage, origin}}`` (every consumer ranks by them)."""
    usage, origin_of = _skill_usage_lookup()
    sc = module_loader("agent.skill_commands")
    for k, info in sorted(sc.get_interactive_skill_commands().items()):
        cat.pairs.append([k, str(info.get("description", "Skill"))])
        name = str(info.get("name") or k.lstrip("/"))
        skills[k] = {"usage": usage(name), "origin": origin_of(name)}


def _skill_collision_notice(module_loader) -> str:
    """The one-line notice for skills whose name is a built-in command (no ``/<name>`` entry;
    ``agent.skill_commands`` guard), ``""`` when none."""
    collision_note = getattr(module_loader("agent.skill_commands"), "skill_command_collision_note", None)
    if collision_note is None:
        return ""
    names = sorted(s["name"] for s in module_loader("tools.skills_tool").find_all_skills())
    return "; ".join(filter(None, map(collision_note, names)))


_CATALOG_REVALIDATE_FLOOR_S = 2.0
_CATALOG_RETRY_DELAY_S = 1.0  # one retry of a degraded build, per scope and watcher notice
_MAX_CATALOG_SCOPES = 64
_CATALOG_LOCK = threading.Lock()
_CATALOG_CACHE: dict[tuple, "_CatalogCacheEntry"] = {}
_CATALOG_INFLIGHT: dict[tuple, "_CatalogFlight"] = {}
_skills_changed_epoch = 0
# (home, project) scopes whose client was answered from a failed skill scan. No file need move when the scan
# works again, so the change watcher retries them (:func:`settled_skill_scans`).
_OWED_SCOPES: dict[tuple, "_OwedScan"] = {}  # least recently answered first, for the cap
_SETTLE_BUDGET_S = 0.25  # half a watcher tick: every other change watch waits for these scans
_owed_turns = 0
_settled_scans = 0
_quiet_epoch = -1  # the skills_epoch in which a scope settled without a notice of its own
_catalog_cache_gen = 0
_catalog_build_seq = 0  # orders every build (sync or background) so an older one never overwrites a newer


@dataclass(frozen=True)
class _CatalogCacheEntry:
    payload: dict
    plugin_tag: tuple | None
    config_stamp: tuple
    skill_sig: Any
    reload_gen: int
    skills_epoch: int
    built_at: float
    degraded: bool = False
    build_seq: int = 0
    failed: tuple[str, ...] = ()  # the loaders whose error text is in the payload's diagnostics
    retried_epoch: int = -1  # the skills_epoch whose one retry is spent; a healthy build clears it

    def announced(self) -> tuple:
        """What clients are told about when it changes: the menu and WHICH loaders failed. An error's
        wording can differ on every attempt, and each announcement makes clients refetch and so retry.
        ``skills_incomplete`` is left out too: a menu that reads the same is no news."""
        menu = {key: value for key, value in self.payload.items() if key != "skills_incomplete"}
        if self.failed:
            menu.update(warning="", plugin_discovery_error="")
        return menu, self.failed


@dataclass
class _CatalogFlight:
    """What a scope's running refresh knows. Every publication meanwhile updates it, so a healthy one renews
    the retry and moves the comparison even if the cache evicts it; eviction alone changes neither."""
    held: _CatalogCacheEntry  # the newest published entry, with the spent retry
    diverged: bool = False  # published entries differed, so some client may hold an outdated menu

    def publish(self, entry: _CatalogCacheEntry) -> None:
        if entry.build_seq >= self.held.build_seq:
            self.diverged = self.diverged or entry.announced() != self.held.announced()
            self.held = entry


@dataclass(frozen=True)
class _OwedScan:
    turn: int  # lowest is scanned next; a client asking again does not move it
    epoch: int  # the skills_epoch the scan last failed in


@dataclass(frozen=True)
class _CatalogScopeState:
    scope_key: tuple | None
    plugin_tag: tuple | None
    config_stamp: tuple
    skill_sig: Any
    reload_gen: int
    skills_epoch: int


def note_skills_changed() -> None:
    """Bump the skill-change epoch when the change watcher observes a disk move."""
    global _skills_changed_epoch
    with _CATALOG_LOCK:
        _skills_changed_epoch += 1


def _owe_skills_notice() -> None:
    """The bound scope's client is getting an answer from a failed skill scan."""
    from agent.skill_commands import _resolve_skill_commands_home, _resolve_skill_commands_project
    scope = (_resolve_skill_commands_home(), _resolve_skill_commands_project())
    with _CATALOG_LOCK:
        held = _OWED_SCOPES.pop(scope, None)
        _OWED_SCOPES[scope] = _OwedScan(held.turn if held else _next_turn_locked(), _skills_changed_epoch)
        while len(_OWED_SCOPES) > _MAX_CATALOG_SCOPES:
            _OWED_SCOPES.pop(next(iter(_OWED_SCOPES)))


def _next_turn_locked() -> int:
    global _owed_turns
    _owed_turns += 1
    return _owed_turns


def _scan_owed(scopes: list[tuple]) -> dict[tuple, bool]:
    """``{scope: readable}`` for as many *scopes*, in order, as start within the budget; always the first.
    Readable means the menu's own scan works: it reads each file again after the (cached) skill listing."""
    from agent import skill_commands
    from agent.runtime_cwd import reset_session_cwd, set_session_cwd
    from agent.runtime_scope import bind_profile_scope
    from tools import skills_tool
    scanned: dict[tuple, bool] = {}
    deadline = time.monotonic() + _SETTLE_BUDGET_S
    with skills_tool.root_signature_memo():  # one walk per skills root, however many scopes share it
        for home, project in scopes:
            if scanned and time.monotonic() >= deadline:
                break
            cwd_token = set_session_cwd(project or os.path.sep)
            try:
                with bind_profile_scope(home, hydrate_secrets=False), skill_commands.watch_scan_failures() as failures:
                    skill_commands.scan_skill_commands(reuse_parses=True, publish=False)
                scanned[home, project] = not failures
            except Exception:  # health: allow BLE001 -- still unreadable: asked again when its turn comes round
                logger.debug("skill scan still failing", exc_info=True)
                scanned[home, project] = False
            finally:
                reset_session_cwd(cwd_token)
    return scanned


def settled_skill_scans(*, rescan: bool) -> int:
    """Change-watcher tick: scan again the scopes owed a notice (free when none is), longest-waiting first,
    until the time budget is spent. One that still fails goes to the back of the queue and says nothing.

    The count moves, sending one notice, when a scope known to fail since the last notice is readable. That
    notice reaches every client, so scopes that failed before it and turn out readable later are not
    news one by one: they share a single follow-up, once all of them had a turn, for a client that missed it."""
    global _settled_scans, _quiet_epoch
    with _CATALOG_LOCK:
        if not _OWED_SCOPES or not rescan:
            return _settled_scans
        waiting = sorted(_OWED_SCOPES, key=lambda scope: _OWED_SCOPES[scope].turn)
    scanned = _scan_owed(waiting)
    with _CATALOG_LOCK:
        now, news = _skills_changed_epoch, False
        for scope, readable in scanned.items():
            owed = _OWED_SCOPES.get(scope)
            if owed is None:
                continue  # evicted, or the cache was cleared, during the scan
            if not readable:
                _OWED_SCOPES[scope] = _OwedScan(_next_turn_locked(), now)
                continue
            del _OWED_SCOPES[scope]
            if owed.epoch == now:
                news = True
            else:
                _quiet_epoch = now
        if news or (_quiet_epoch == now and all(owed.epoch == now for owed in _OWED_SCOPES.values())):
            _settled_scans += 1
            _quiet_epoch = -1
        return _settled_scans


def clear_command_catalog_cache() -> None:
    """Drop cached command catalogs (test isolation)."""
    global _catalog_cache_gen, _quiet_epoch
    with _CATALOG_LOCK:
        _CATALOG_CACHE.clear()
        _OWED_SCOPES.clear()
        _quiet_epoch = -1
        _catalog_cache_gen += 1


def _stat_stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        return None


def _plugin_registration_tag(plugins_mod) -> tuple | None:
    """In-memory tag of the active home's plugin registrations (zero discovery I/O)."""
    get_mgr = getattr(plugins_mod, "get_plugin_manager", None)
    if get_mgr is None:
        return None
    try:
        mgr = get_mgr()
        cmd_sig = tuple(
            (k, str(v.get("description") or ""), v.get("busy_policy"), v.get("argument_mode"), v.get("args_hint"))
            for k, v in sorted((getattr(mgr, "_plugin_commands", None) or {}).items())
            if isinstance(v, dict)
        )
        skill_sig = tuple(str(m.get("name") or "") for m in mgr.list_plugin_skill_metadata())
        return (bool(getattr(mgr, "_discovered", False)), cmd_sig, skill_sig)
    except Exception:  # health: allow BLE001 -- degraded plugin manager falls back to uncached build
        return None


def _catalog_scope_state(load_cfg, module_loader) -> _CatalogScopeState:
    from agent.skill_commands import (
        _resolve_skill_commands_home,
        _resolve_skill_commands_platform,
        _resolve_skill_commands_project,
        published_skill_signature,
        skill_commands_reload_generation,
    )
    platform = _resolve_skill_commands_platform()
    home = _resolve_skill_commands_home()
    project = _resolve_skill_commands_project()
    skill_key = (platform, home, project)
    plugins_mod = None
    with contextlib.suppress(Exception):
        plugins_mod = module_loader("hermes_cli.plugins")
    sc_mod = None
    with contextlib.suppress(Exception):
        sc_mod = module_loader("agent.skill_commands")
    candidate = (
        platform, home, project, load_cfg, module_loader,
        getattr(plugins_mod, "get_plugin_commands", None),
        getattr(sc_mod, "get_interactive_skill_commands", None),
    )
    try:
        hash(candidate)
        scope_key: tuple | None = candidate
    except TypeError:
        scope_key = None
    home_path = Path(home) if home else None
    config_stamp = (
        (_stat_stamp(home_path / "config.yaml"), _stat_stamp(home_path / "skills" / ".usage.json"))
        if home_path is not None else (None, None)
    )
    with _CATALOG_LOCK:
        skills_epoch = _skills_changed_epoch
    return _CatalogScopeState(
        scope_key=scope_key,
        plugin_tag=_plugin_registration_tag(plugins_mod),
        config_stamp=config_stamp,
        skill_sig=published_skill_signature(skill_key),
        reload_gen=skill_commands_reload_generation(),
        skills_epoch=skills_epoch,
    )


def _copy_command_meta(meta: dict) -> dict:
    return {k: list(v) if isinstance(v, list) else dict(v) if isinstance(v, dict) else v for k, v in meta.items()}


def _copy_catalog(payload: dict) -> dict:
    return {
        "pairs": [row[:] for row in payload["pairs"]],
        "sub": {k: v[:] for k, v in payload["sub"].items()},
        "canon": dict(payload["canon"]),
        "commands": {k: _copy_command_meta(v) for k, v in payload["commands"].items()},
        "categories": [{"name": c["name"], "pairs": [row[:] for row in c["pairs"]]} for c in payload["categories"]],
        "skills": {k: dict(v) for k, v in payload["skills"].items()},
        "skill_count": payload["skill_count"],
        "warning": payload["warning"],
        "plugin_discovery_error": payload["plugin_discovery_error"],
        "plugin_commands": dict(payload["plugin_commands"]),
        "plugin_busy_commands": list(payload["plugin_busy_commands"]),
        "retired": dict(payload["retired"]),
        **({"skills_incomplete": True} if payload.get("skills_incomplete") else {}),
    }


def _lookup_catalog_entry(scope_key: tuple) -> _CatalogCacheEntry | None:
    with _CATALOG_LOCK:
        entry = _CATALOG_CACHE.get(scope_key)
        if entry is not None:
            _CATALOG_CACHE.pop(scope_key, None)
            _CATALOG_CACHE[scope_key] = entry
        return entry


def _next_build_seq() -> int:
    global _catalog_build_seq
    with _CATALOG_LOCK:
        _catalog_build_seq += 1
        return _catalog_build_seq


def _store_catalog_entry_locked(scope_key: tuple, entry: _CatalogCacheEntry) -> bool:
    current = _CATALOG_CACHE.get(scope_key)
    if current is not None and current.build_seq > entry.build_seq:
        return False  # a build that started later already published: never roll it back
    flight = _CATALOG_INFLIGHT.get(scope_key)
    if entry.degraded:
        held = flight.held if flight is not None else None
        known = [e.retried_epoch for e in (current, held) if e is not None]
        entry = replace(entry, retried_epoch=max([entry.retried_epoch, *known]))
    if flight is not None:
        flight.publish(entry)
    _CATALOG_CACHE.pop(scope_key, None)
    _CATALOG_CACHE[scope_key] = entry
    while len(_CATALOG_CACHE) > _MAX_CATALOG_SCOPES:
        _CATALOG_CACHE.pop(next(iter(_CATALOG_CACHE)), None)
    return True


def _store_catalog_entry(scope_key: tuple, entry: _CatalogCacheEntry) -> None:
    with _CATALOG_LOCK:
        _store_catalog_entry_locked(scope_key, entry)


def _build_command_catalog(load_cfg, module_loader) -> tuple[dict, bool, tuple[str, ...]]:
    """``(payload, degraded, failed)``: ``failed`` names the loaders that raised; a skill lookup that
    answered from its previous map is degraded without one."""
    cat = _Catalog()
    _catalog_registry(cat, module_loader)
    warning = plugin_error = ""
    failed: list[str] = []
    stale_skills = skills_listed = False
    skills: dict[str, dict] = {}
    failures: list[str] = []
    # Each loader is a degrade boundary: user config, third-party plugin registration and skill
    # files can raise anything, and one failing source must never blank the whole palette.
    try:
        _catalog_quick_commands(cat, load_cfg)
    except Exception as e:
        failed.append("quick_commands")
        logger.debug("quick_commands discovery failed", exc_info=True)
        warning = f"quick_commands discovery unavailable: {e}"
    try:
        _catalog_plugin_commands(cat, module_loader)
    except Exception as e:
        failed.append("plugins")
        logger.debug("plugin command discovery failed", exc_info=True)
        plugin_error = str(e) or type(e).__name__
        warning = warning or f"plugin command discovery unavailable: {e}"
    try:
        from agent.skill_commands import watch_scan_failures
        with watch_scan_failures() as failures:
            _catalog_skills(cat, skills, module_loader)  # always runs: skills must list even when a loader failed
            skills_listed = True
            collision_note = _skill_collision_notice(module_loader)
        stale_skills = bool(failures)  # the previous map was served: not a fresh answer
        warning = warning or collision_note
    except Exception as e:
        failed.append("skills")
        logger.debug("skill discovery failed", exc_info=True)
        warning = f"skill discovery unavailable: {e}"
    if failures:
        _owe_skills_notice()
    payload = {
        "pairs": cat.pairs, "sub": {k: v[:] for k, v in module_loader("hermes_cli.commands").SUBCOMMANDS.items()},
        "canon": cat.canon,
        "commands": cat.commands,
        "categories": [{"name": c, "pairs": rows} for c, rows in cat.cat_map.items()],
        "skills": skills, "skill_count": len(skills), "warning": warning, "plugin_discovery_error": plugin_error,
        "plugin_commands": cat.plugin_commands, "plugin_busy_commands": cat.plugin_busy_commands,
        # ``/old`` -> rendered rename notice: clients answer these before alias or fuzzy matching.
        "retired": module_loader("hermes_cli.commands").retired_command_notices()}
    if failures or not skills_listed:  # not ``degraded``: another loader's failure leaves the skill list whole
        payload["skills_incomplete"] = True
    return payload, stale_skills or bool(failed), tuple(failed)


def _make_catalog_entry(
    built: tuple[dict, bool, tuple[str, ...]], before: _CatalogScopeState, after: _CatalogScopeState, build_seq: int,
) -> _CatalogCacheEntry:
    # Label with the registrations the build actually read: ``after`` only when nothing moved, or when
    # this build's own first discovery moved them; a reload racing the build keeps ``before``, so the
    # next lookup misses and rebuilds instead of serving the older plugin section under the new tag.
    payload, degraded, failed = built
    tag = before.plugin_tag
    if tag is None or tag == after.plugin_tag or not tag[0]:
        tag = after.plugin_tag
    return _CatalogCacheEntry(
        payload=payload, plugin_tag=tag, config_stamp=before.config_stamp,
        skill_sig=after.skill_sig, reload_gen=before.reload_gen,
        skills_epoch=before.skills_epoch, built_at=time.monotonic(), degraded=degraded, build_seq=build_seq,
        failed=failed,
    )


def _disk_skill_sig_moved(entry: _CatalogCacheEntry) -> bool:
    """True when the live skill-dir signature differs from the one *entry* was built against."""
    from agent.skill_commands import _skill_dirs_signature
    try:
        return _skill_dirs_signature() != entry.skill_sig
    except Exception:  # health: allow BLE001 -- an unreadable signature must rebuild, not serve stale
        return True


def _schedule_catalog_refresh(
    scope_key: tuple, held: _CatalogCacheEntry, load_cfg, module_loader, on_refresh, *, retry: bool = False,
) -> None:
    """Single-flight background rebuild for *scope_key* (caller must hold the active profile/cwd context).
    ``held``: the entry clients were last told about, with its spent retry (see ``_CatalogFlight``).
    ``retry``: rebuild a degraded entry once, after a pause; the watcher's notice is already spent, so
    nothing else would. A retry that fails too is the last until the next notice or healthy build."""
    with _CATALOG_LOCK:
        if scope_key in _CATALOG_INFLIGHT:
            return
        cached = _CATALOG_CACHE.get(scope_key)
        flight = _CatalogFlight(held)
        if cached is not None:
            flight.publish(cached)  # another request may have published since the caller read ``held``
        if retry:
            if cached is None or not cached.degraded or flight.held.retried_epoch == _skills_changed_epoch:
                return
            flight.held = replace(flight.held, retried_epoch=_skills_changed_epoch)
            _CATALOG_CACHE[scope_key] = replace(cached, retried_epoch=_skills_changed_epoch)
        _CATALOG_INFLIGHT[scope_key] = flight
        cache_gen = _catalog_cache_gen
    from agent.memory_provider import spawn_context_thread

    def _refresh() -> None:
        if retry:
            time.sleep(_CATALOG_RETRY_DELAY_S)
        notify = False
        with _CATALOG_LOCK:
            flight_epoch = _skills_changed_epoch
        try:
            build_seq = _next_build_seq()
            before = _catalog_scope_state(load_cfg, module_loader)
            built = _build_command_catalog(load_cfg, module_loader)
            after = _catalog_scope_state(load_cfg, module_loader)
            entry = _make_catalog_entry(built, before, after, build_seq)
            with _CATALOG_LOCK:
                if cache_gen == _catalog_cache_gen and _store_catalog_entry_locked(scope_key, entry):
                    notify = flight.diverged
        except Exception:  # health: allow BLE001 -- background refresh must never crash the daemon or clobber cached data
            logger.debug("background command_catalog refresh failed", exc_info=True)
        finally:
            with _CATALOG_LOCK:
                _CATALOG_INFLIGHT.pop(scope_key, None)
                # A watcher event during the flight may have been answered from this older scan
                # (the refetch joined it): rescan once more so that change still reaches clients.
                follow_up = cache_gen == _catalog_cache_gen and flight_epoch != _skills_changed_epoch
        with contextlib.suppress(Exception):  # the retry call is a no-op after a healthy build
            _schedule_catalog_refresh(scope_key, flight.held, load_cfg, module_loader, on_refresh, retry=not follow_up)
        if notify and on_refresh is not None:
            try:
                on_refresh()
            except Exception:  # health: allow BLE001 -- notification failure must not escape daemon thread
                logger.debug("command_catalog refresh notify failed", exc_info=True)

    try:
        spawn_context_thread(_refresh, name="catalog-revalidate", daemon=True).start()
    except BaseException:
        with _CATALOG_LOCK:
            _CATALOG_INFLIGHT.pop(scope_key, None)
        raise


def command_catalog(load_cfg=None, module_loader=import_module, scope=None, on_refresh=None) -> dict:
    """Registry-backed slash metadata, categorized, no aliases. Discovery failures land in ``warning``
    (skills' message wins, then quick commands', then plugins'); only with no failure does it carry
    the built-in-name collision notice for skills that have no ``/<name>`` (empty when none). A plugin
    discovery failure is also ``plugin_discovery_error`` (empty when it worked), so a client can tell
    "no plugin commands" from "plugin commands unknown" without parsing ``warning``.
    ``skills_incomplete`` is ``True`` when this answer's skill list is empty or outdated because skills
    could not be read, and absent otherwise. Quick
    command, plugin command and skill discovery are all home-keyed, so ``scope`` (a context manager
    binding the calling session's profile home and workspace) wraps every loader: project-local skills
    register for the repo the session is actually in (#114359), and a profile-routed palette never
    lists the launch profile's quick/plugin commands. A scope that cannot bind (unknown profile)
    raises out of here — the caller maps it to 4064 like ``complete.slash`` (#124651).

    Previously built scopes with an ``on_refresh`` callback are served stale-while-revalidate: a
    cached palette returns immediately while any stale or degraded scope rescans in a context-bound
    background thread and invokes ``on_refresh`` if the rebuilt palette or the set of failed loaders
    changed (new wording of the same failure shows on the next fetch). Callers without
    ``on_refresh`` rebuild stale/degraded entries synchronously so they never receive an unnotified
    stale palette. Explicit reloads (``reload_skills`` / ``reload-plugins``) bypass stale entries
    immediately."""
    if load_cfg is None:
        from hermes_cli.config import load_config_readonly
        load_cfg = load_config_readonly
    with scope if scope is not None else contextlib.nullcontext():
        state = _catalog_scope_state(load_cfg, module_loader)
        entry = _lookup_catalog_entry(state.scope_key) if state.scope_key is not None else None
        if entry is not None and entry.reload_gen == state.reload_gen and entry.plugin_tag == state.plugin_tag:
            stale = (
                entry.degraded
                or (time.monotonic() - entry.built_at) >= _CATALOG_REVALIDATE_FLOOR_S
                or entry.config_stamp != state.config_stamp
                or entry.skills_epoch != state.skills_epoch
                or entry.skill_sig != state.skill_sig
                # No callback to correct a stale answer later: check the disk itself.
                or (on_refresh is None and _disk_skill_sig_moved(entry))
            )
            if not stale:
                return _copy_catalog(entry.payload)
            if on_refresh is not None and state.scope_key is not None:
                _schedule_catalog_refresh(state.scope_key, entry, load_cfg, module_loader, on_refresh)
                return _copy_catalog(entry.payload)
        build_seq = _next_build_seq()
        built = _build_command_catalog(load_cfg, module_loader)
        if state.scope_key is not None:
            entry = _make_catalog_entry(built, state, _catalog_scope_state(load_cfg, module_loader), build_seq)
            _store_catalog_entry(state.scope_key, entry)
            if entry.degraded and on_refresh is not None:
                with contextlib.suppress(Exception):  # the answer is built: a retry that cannot start must not lose it
                    _schedule_catalog_refresh(state.scope_key, entry, load_cfg, module_loader, on_refresh, retry=True)
        return _copy_catalog(built[0])


def slash_completions(text: str = "", scope=None) -> dict:
    """``scope`` binds the calling session's profile and workspace around the skill/bundle lookups
    (home- and cwd-keyed) so the popup offers the project-local skills ``command.dispatch`` accepts
    for that session (#114359)."""
    if not text.startswith("/"):
        return {"items": []}
    from hermes_cli.commands_completion import SlashCommandCompleter
    from prompt_toolkit.document import Document
    from prompt_toolkit.formatted_text import to_plain_text
    from agent.skill_commands import get_interactive_skill_commands
    from agent.skill_bundles import get_skill_bundles
    with scope if scope is not None else contextlib.nullcontext():
        skill_commands, skill_bundles = dict(get_interactive_skill_commands()), dict(get_skill_bundles())
    completer = SlashCommandCompleter(
        skill_commands_provider=lambda: skill_commands, skill_bundles_provider=lambda: skill_bundles)
    # `kind` reaches the TUI as data (from the providers, not sniffed from ⚡/▣ glyphs):
    # skills/bundles are the only completions for an inline `/skill` typed mid-message.
    skill_names = {key.lstrip("/").lower() for key in (*skill_commands, *skill_bundles)}

    def to_items(doc: Document) -> list[dict]:
        # display/display_meta are FormattedText; the TUI contract is a plain string
        # (the raw list trips Ink's row layout into 1-char truncation).
        return [
            {
                "text": c.text, "display": to_plain_text(c.display) if c.display else c.text,
                "meta": to_plain_text(c.display_meta) if c.display_meta else "",
                "kind": "skill" if c.text.strip().lstrip("/").lower() in skill_names else "command"}
            for c in completer.get_completions(doc, None)]
    items = to_items(Document(text, len(text)))
    # Rank + bound while a `/token` is under the cursor (the one stage skills are
    # offered at); an argument stage (`/personality `) keeps its command's order.
    if text.rsplit(" ", 1)[-1].startswith("/"):
        score_of = None
        # Command-token stage: the completer only emits name-prefix matches, so merge in
        # catalog entries whose name SUBSTRING or DESCRIPTION words match (name outranks description).
        if " " not in text and len(text) > 1:
            from tui_gateway.slash_fuzzy import fuzzy_rank_slash_items, normalize_slash_search_query
            items, score_of = fuzzy_rank_slash_items(
                items, to_items(Document("/", 1)), normalize_slash_search_query(text))
        usage, origin_of = _skill_usage_lookup()
        items = _rank_slash_completions(items, usage, origin_of, browsing=text == "/", score_of=score_of)
    else:
        items = items[:_SLASH_COMPLETION_LIMIT]
    text_lower = text.lower()
    for extra_text, extra_meta in _SLASH_EXTRAS:
        if extra_text.startswith(text_lower) and not any(item["text"] == extra_text for item in items):
            items.append({**_item(extra_text, extra_meta), "kind": "command"})
    items += _tui_verbose_mode_completions(text)
    if (details_items := _details_completions(text, "/verbose details")) is not None:
        bare = not text[len("/verbose details"):]  # the candidates carry their own leading space
        return {"items": details_items, "replace_from": len(text) if bare else text.rfind(" ") + 1}
    return {"items": items, "replace_from": text.rfind(" ") + 1 if " " in text else 1}
