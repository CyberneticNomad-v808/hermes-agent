"""Regression tests for the find_all_skills discovery cache (#58985 salvage).

Covers the cache-signature fix layered on the cherry-picked contributor
commit: the original keyed the cache on the max mtime of only the TOP-LEVEL
scan dirs, so adding/removing a skill inside a category subdir (which bumps
the category dir's mtime, not the root's) served a stale list indefinitely.
The signature now covers roots + immediate children (mirroring
hermes_cli/profiles.py::_count_skills) plus the disabled-set, with a short
TTL bounding in-place SKILL.md edit staleness.
"""

import time

import pytest

import tools.skills_tool as st


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch, tmp_path):
    """Isolate every test: clear the module cache and point the scan at
    an empty external-dirs list + a tmp skills root."""
    st._SKILLS_CACHE.clear()
    monkeypatch.setattr(st, "_skills_dir", lambda: tmp_path / "skills")
    monkeypatch.setattr(
        "agent.skill_utils.get_external_skills_dirs", list
    )
    monkeypatch.setattr(st, "_get_disabled_skill_names", lambda: set())
    yield
    st._SKILLS_CACHE.clear()


def _write_skill(root, category, name, description="a skill"):
    d = root / "skills" / category / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n# {name}\n",
        encoding="utf-8",
    )
    return d


def test_cache_hit_serves_copies_not_cache_objects(tmp_path):
    """Callers mutate the returned dicts (web_server annotates
    s['enabled']/s['usage']) — the cache must hand out per-call copies."""
    _write_skill(tmp_path, "cat-a", "skill-one")
    first = st.find_all_skills()
    assert [s["name"] for s in first] == ["skill-one"]

    # Mutate what the first caller got; the next (cached) call must be clean.
    first[0]["enabled"] = False
    first.append({"name": "junk"})

    second = st.find_all_skills()
    assert [s["name"] for s in second] == ["skill-one"]
    assert "enabled" not in second[0], "cache poisoned by caller mutation"
    assert second is not first


def test_disabled_and_full_views_cached_separately(tmp_path, monkeypatch):
    _write_skill(tmp_path, "cat-a", "skill-one")
    _write_skill(tmp_path, "cat-a", "skill-two")
    monkeypatch.setattr(st, "_get_disabled_skill_names", lambda: {"skill-two"})

    filtered = sorted(s["name"] for s in st.find_all_skills())
    everything = sorted(s["name"] for s in st.find_all_skills(skip_disabled=True))
    assert filtered == ["skill-one"]
    assert everything == ["skill-one", "skill-two"]


@pytest.mark.parametrize("fails", ["read", "walk"])
def test_a_scan_the_host_cut_short_is_not_kept(tmp_path, monkeypatch, fails):
    """Out of file descriptors, the listing keeps what it could read but must not be cached: nothing on
    disk changes when descriptors come back, so no signature would ever retire it."""
    import errno
    import os

    for name in ("one", "two"):
        _write_skill(tmp_path, name, name)
    lost, refused = str(tmp_path / "skills" / "two"), OSError(errno.EMFILE, "Too many open files")
    read, walk, broken = st._read_skill_text, os.walk, [True]

    def reading(path):
        if broken[0] and fails == "read" and str(path).startswith(lost):
            raise refused
        return read(path)

    def walking(top, **kw):
        for row in walk(top, **kw):
            row[1].sort(reverse=True)  # visit the unreadable sibling first
            if broken[0] and fails == "walk" and row[0].startswith(lost):
                if kw.get("onerror"):
                    kw["onerror"](refused)
                # os.walk skips this subtree, not the remaining siblings.
                row[1].clear()
                continue
            yield row

    monkeypatch.setattr(st, "_read_skill_text", reading)
    monkeypatch.setattr(os, "walk", walking)
    assert [s["name"] for s in st.find_all_skills()] == ["one"]
    broken[0] = False
    assert [s["name"] for s in st.find_all_skills()] == ["one", "two"]
    broken[0] = True
    st.clear_skills_cache()
    with pytest.raises(OSError, match="Too many open files"):  # a caller that must not show a short list
        st._skill_catalog(strict=True)
