"""skill_manage operations[] batch (#95681 arc, maintainer-approved).

Memory-tool pattern: several ops on ONE skill, atomically — create + N
supporting files, or SKILL.md + the script it references, in one call.
Any failure rolls the skill directory back to its pre-batch state.
"""
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

SK = (
    "---\nname: {n}\ndescription: Use when probing batch ops. Behavior.\n---\n"
    "# Probe\nStep 1.\n"
)


class TestSkillManageBatch(unittest.TestCase):
    def setUp(self):
        self.home = tempfile.mkdtemp(prefix="skmbatch_t_")
        os.environ["HERMES_HOME"] = self.home
        os.environ["HERMES_YOLO_MODE"] = "1"
        os.makedirs(os.path.join(self.home, "skills"), exist_ok=True)
        # Re-import against the temp home (module caches SKILLS_DIR).
        import importlib

        import tools.skill_manager_tool as smt
        importlib.reload(smt)
        self.smt = smt

    def tearDown(self):
        shutil.rmtree(self.home, ignore_errors=True)

    def _call(self, name, ops):
        # Inject the per-op name (tests were written per-skill; the
        # interface is name-per-op, maintainer-directed).
        for op in ops:
            op.setdefault("name", name)
        return json.loads(self.smt.skill_manage(action="", name="", operations=ops))

    def test_undo_display_rename_preserves_later_support_edit(self):
        from pathlib import Path
        from tools import skill_ledger

        folder = Path(self.home) / "skills" / "alpha"
        (folder / "references").mkdir(parents=True)
        note = folder / "references" / "note.md"
        note.write_text("before")
        marker = folder / "SKILL.md"
        marker.write_text(SK.format(n="first"))
        result = self._call("first", [
            dict(action="patch", old_string="name: first", new_string="name: fresh"),
            dict(action="write_file", name="alpha", file_path="references/note.md", file_content="later"),
        ])
        self.assertTrue(result["success"], result)
        rename, = skill_ledger.list_entries("first")
        ok, message = skill_ledger.rollback_entry(rename["id"])
        self.assertTrue(ok, message)
        self.assertEqual(marker.read_text(), SK.format(n="first"))
        self.assertEqual(note.read_text(), "later")

    def test_missing_before_image_never_publishes_destructive_undo(self):
        from pathlib import Path
        from tools import skill_ledger

        folder = Path(self.home) / "skills" / "alpha"
        (folder / "references").mkdir(parents=True)
        (folder / "references" / "note.md").write_text("keep")
        (folder / "SKILL.md").write_text(SK.format(n="first"))
        with patch.object(skill_ledger, "capture_before", return_value=None):
            result = self._call("first", [dict(action="patch", old_string="name: first", new_string="name: fresh")])
        self.assertTrue(result["success"], result)
        self.assertEqual(skill_ledger.list_entries("first"), [])
        self.assertEqual((folder / "SKILL.md").read_text(), SK.format(n="fresh"))
        self.assertEqual((folder / "references" / "note.md").read_text(), "keep")

    def test_remove_last_file_preserves_undo(self):
        from pathlib import Path
        from tools import skill_ledger

        folder = Path(self.home) / "skills" / "solo"
        folder.mkdir()
        marker = folder / "SKILL.md"
        marker.write_text(SK.format(n="solo"))
        result = self._call("solo", [dict(action="remove_file", file_path="SKILL.md")])
        self.assertTrue(result["success"], result)
        self.assertFalse(marker.exists())
        entry, = skill_ledger.list_entries("solo")
        self.assertEqual(entry["after"], [])
        ok, message = skill_ledger.rollback_entry(entry["id"])
        self.assertTrue(ok, message)
        self.assertEqual(marker.read_text(), SK.format(n="solo"))

    def test_create_plus_files_atomic(self):
        r = self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "write_file", "file_path": "scripts/r.py", "file_content": "pass"},
        ])
        self.assertTrue(r["success"], r)
        self.assertEqual(r["operations_applied"], 3)
        base = os.path.join(self.home, "skills", "probe")
        for rel in ("SKILL.md", "references/a.md", "scripts/r.py"):
            self.assertTrue(os.path.exists(os.path.join(base, rel)), rel)

    def test_advisory_findings_ride_on_the_op_result(self):
        # operations[] is the only call shape, so a finding the per-op handler attaches must
        # survive into the batch row or the linter is silent for every model call.
        from tools.skill_linter import _BODY_SOFT_BUDGET_CHARS
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [{"action": "patch", "old_string": "Step 1.",
                                  "new_string": "- rule; why.\n" * (_BODY_SOFT_BUDGET_CHARS // 12 + 1)}])
        self.assertTrue(r["success"], r)
        rules = {w["rule"] for w in r["results"][0]["lint_warnings"]}
        self.assertIn("oversized-body", rules)

    def test_midbatch_failure_rolls_back_existing_skill(self):
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."},
            {"action": "write_file", "file_path": "bad/nope.md", "file_content": "x"},
        ])
        self.assertFalse(r["success"])
        self.assertEqual(r["failed_index"], 1)
        content = open(os.path.join(self.home, "skills", "probe", "SKILL.md")).read()
        self.assertIn("Step 1.", content)       # patch undone
        self.assertNotIn("Step ONE.", content)

        from tools import skill_ledger, skill_usage

        self.assertEqual([e["action"] for e in skill_ledger.list_entries("probe")], ["create"])
        self.assertEqual(skill_usage.load_usage()["probe"].get("patch_count", 0), 0)
        retry = self._call("probe", [{"action": "patch", "old_string": "Step 1.", "new_string": "Step ONE."}])
        self.assertTrue(retry["success"], retry)
        self.assertEqual([e["action"] for e in skill_ledger.list_entries("probe")], ["patch", "create"])
        self.assertEqual(skill_usage.load_usage()["probe"]["patch_count"], 1)

    def test_committed_patches_keep_each_intermediate_revision(self):
        from pathlib import Path

        from tools import skill_ledger

        result = self._call("probe", [
            {"action": "create", "content": SK.format(n="probe")},
            {"action": "patch", "old_string": "Step 1.", "new_string": "Step 2."},
            {"action": "patch", "old_string": "Step 2.", "new_string": "Step 3."},
        ])
        self.assertTrue(result["success"], result)
        last, first, created = skill_ledger.list_entries("probe")
        self.assertEqual(created["after"], first["before"])
        self.assertEqual(first["after"], last["before"])
        path = Path(self.home, "skills", "probe", "SKILL.md")
        for entry, step in ((last, "Step 2."), (first, "Step 1.")):
            ok, message = skill_ledger.rollback_entry(entry["id"])
            self.assertTrue(ok, message)
            self.assertIn(step, path.read_text())

    def test_interrupt_after_create_rolls_back_before_propagating(self):
        from tools import skill_ledger

        for error in (KeyboardInterrupt, RuntimeError):
            with self.subTest(error=error), patch.object(skill_ledger, "prepare_entry", side_effect=error):
                ops = [{"action": "create", "content": SK.format(n="fresh")},
                       {"action": "write_file", "file_path": "references/a.md", "file_content": "a"}]
                if error is KeyboardInterrupt:
                    with self.assertRaises(KeyboardInterrupt):
                        self._call("fresh", ops)
                else:
                    self.assertEqual(self._call("fresh", ops)["failed_index"], 0)
                self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "fresh")))
                self.assertEqual(skill_ledger.list_entries("fresh"), [])

    def test_failed_batch_groups_writes_by_actual_directory(self):
        from pathlib import Path

        dispatch = self.smt._skill_manage_from

        def add_sibling(payload, **kwargs):
            if payload["action"] == "patch":
                sibling.write_bytes(b"keep")
            return dispatch(payload, **kwargs)

        for name, alias, adopted in [("fresh", "display", True), ("other", "cat/other", True),
                                     ("new", "cat/new", False)]:
            folder = Path(self.home) / "skills" / "cat" / name
            if adopted:
                folder.mkdir(parents=True)
            sibling = folder / "foreign"
            with self.subTest(alias=alias), patch.object(self.smt, "_skill_manage_from", add_sibling):
                result = self._call(alias, [
                    {"action": "create", "name": name, "category": "cat", "content": SK.format(n=alias.split("/")[-1])},
                    {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
                    {"action": "patch", "old_string": "absent", "new_string": "no"},
                ])
                self.assertEqual(result["failed_index"], 2)
                self.assertFalse((folder / "references/a.md").exists())
                self.assertFalse((folder / "SKILL.md").exists())
                self.assertEqual(sibling.read_bytes(), b"keep")

    def test_batch_create_does_not_claim_another_writers_file(self):
        from pathlib import Path

        folder = Path(self.home) / "skills" / "fresh"
        target = folder / "references" / "a.md"
        dispatch = self.smt._skill_manage_from

        def concurrent_write(payload, **kwargs):
            if payload["action"] == "write_file":
                target.parent.mkdir()
                target.write_bytes(b"independent")
            return dispatch(payload, **kwargs)

        with patch.object(self.smt, "_skill_manage_from", concurrent_write):
            result = self._call("fresh", [
                {"action": "create", "content": SK.format(n="fresh")},
                {"action": "write_file", "file_path": "references/a.md", "file_content": "batch"},
                {"action": "patch", "old_string": "absent", "new_string": "no"},
            ])
        self.assertEqual(target.read_bytes(), b"independent")
        self.assertFalse((folder / "SKILL.md").exists())
        self.assertEqual(result["failed_index"], 1)

        # A blocked scan can remove an adopted directory before rollback sees it.
        os.mkdir(os.path.join(self.home, "skills", "blocked"))
        with patch.object(self.smt, "_security_scan_skill", side_effect=[None, "blocked"]):
            result = self._call("fresh", [
                {"name": "second", "action": "create", "content": SK.format(n="second")},
                {"name": "blocked", "action": "create", "content": SK.format(n="blocked")},
            ])
        self.assertEqual(result["failed_index"], 1)
        self.assertIn("all touched skills rolled back", result["error"])
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "blocked")))
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "second")))

    def test_unverified_write_prevents_full_rollback_claim(self):
        from tools import skill_manager_batch as batch

        version = batch._file_version

        def unreadable(path, *args):
            if path.name == "SKILL.md" and path.exists():
                raise PermissionError("unreadable")
            return version(path, *args)

        with patch.object(batch, "_file_version", unreadable):
            result = self._call("fresh", [{"action": "create", "content": SK.format(n="fresh")}])
        self.assertIn("ROLLBACK INCOMPLETE", result["error"])
        self.assertNotIn("all touched skills rolled back", result["error"])

    def test_metadata_change_does_not_keep_rejected_skill_live(self):
        path = os.path.join(self.home, "skills", "fresh", "SKILL.md")

        def reject(*args):
            os.utime(path, (1, 1))
            return "rejected scan"

        with patch.object(self.smt, "_security_scan_skill", reject):
            result = self._call("fresh", [{"action": "create", "content": SK.format(n="fresh")}])
        self.assertIn("rejected scan", result["error"])
        self.assertFalse(os.path.exists(path))

    def test_missing_write_does_not_authorize_parent_cleanup(self):
        from pathlib import Path

        folder = Path(self.home) / "skills" / "fresh"
        parent = folder / "references"
        dispatch = self.smt._skill_manage_from

        def replace_parent(payload, **kwargs):
            if payload["action"] == "patch":
                (parent / "a.md").unlink()
                parent.rename(folder / "old")
                parent.mkdir()
            return dispatch(payload, **kwargs)

        with patch.object(self.smt, "_skill_manage_from", replace_parent):
            result = self._call("fresh", [
                {"action": "create", "content": SK.format(n="fresh")},
                {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
                {"action": "patch", "old_string": "absent", "new_string": "no"},
            ])
        self.assertEqual(result["failed_index"], 2)
        self.assertTrue(parent.is_dir())
        self.assertFalse((folder / "SKILL.md").exists())

    @unittest.skipUnless(os.name == "posix", "Directory pins use POSIX descriptors")
    def test_failed_category_pin_closes_descriptor(self):
        from pathlib import Path
        from tools import skill_manager_batch as batch

        writes = batch._BatchWrites()
        with patch.object(os, "fstat", side_effect=OSError("unavailable")), \
                patch.object(os, "close", wraps=os.close) as close:
            writes.pin_category(Path(self.home))
            writes.close()
            close.assert_called_once()
        self.assertFalse(writes.parents)

    def test_category_removed_before_child_mkdir(self):
        from pathlib import Path

        target = Path(self.home) / "skills" / "new" / "fresh"
        mkdir = Path.mkdir
        removed = []

        def race(path, *args, **kwargs):
            if path == target and not removed:
                path.parent.rmdir()
                removed.append(True)
            return mkdir(path, *args, **kwargs)

        with patch.object(Path, "mkdir", race):
            result = self._call("fresh", [
                {"action": "create", "category": "new", "content": SK.format(n="fresh")},
            ])
        self.assertTrue(removed)
        self.assertTrue(result["success"], result)
        self.assertTrue((target / "SKILL.md").is_file())

    def test_failed_create_removes_its_new_category(self):
        result = self._call("fresh", [
            {"action": "create", "category": "new", "content": SK.format(n="fresh")},
            {"action": "patch", "old_string": "absent", "new_string": "no"},
        ])
        self.assertEqual(result["failed_index"], 1)
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "new")))

    def test_blocked_scan_after_create_allows_retry(self):
        with patch.object(self.smt, "_security_scan_skill", side_effect=[None, "blocked"]):
            result = self._call("fresh", [
                {"action": "create", "content": SK.format(n="fresh")},
                {"action": "patch", "old_string": "Step 1.", "new_string": "Step A."},
            ])
        self.assertEqual(result["failed_index"], 1)
        self.assertIn("blocked", result["error"])
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "fresh")))

    def test_operation_exception_rolls_back_creation(self):
        from tools import skill_ledger, skill_usage

        # Exceed the filesystem component limit, not the tool's content limit.
        r = self._call("fresh", [
            {"action": "create", "content": SK.format(n="fresh")},
            {"action": "write_file", "file_path": "references/" + "x" * 300 + ".md", "file_content": "x"},
        ])
        self.assertEqual(r["failed_index"], 1)
        self.assertIn("all touched skills rolled back", r["error"])
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "fresh")))
        self.assertEqual(skill_ledger.list_entries("fresh"), [])
        self.assertNotIn("fresh", skill_usage.load_usage())

    def test_failed_create_batch_removes_partial_skill(self):
        from tools import skill_usage

        ops = [
            {"action": "create", "content": SK.format(n="fresh")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
        ]
        bad = {"action": "write_file", "file_path": "../escape.md", "file_content": "x"}
        with patch.object(skill_usage, "_emit_skill_lifecycle") as emit:
            r = self._call("fresh", [*ops, bad])
            self.assertEqual(r["failed_index"], 2)
            self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "fresh")))
            emit.assert_not_called()
            self.assertNotIn("fresh", skill_usage.load_usage())
            self.assertTrue(self._call("fresh", ops)["success"])
            self.assertEqual([event.args for event in emit.call_args_list],
                             [("fresh", "created"), ("fresh", "edited")])

    def test_validation_rules(self):
        # delete as SOLE op routes to the real delete (works)
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [{"action": "delete"}])
        self.assertTrue(r["success"], r)
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "probe")))
        # delete mixed with other ops rejected
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "X."},
            {"action": "delete"},
        ])
        self.assertFalse(r["success"])
        self.assertIn("SOLE", r["error"])
        # create must be first
        r = self._call("x", [
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "create", "content": SK.format(n="x")},
        ])
        self.assertFalse(r["success"])
        # a non-string create category is a JSON error (never a TypeError) and, rejected
        # pre-effect, leaves no skill_batch_ snapshot tempdir behind.
        with tempfile.TemporaryDirectory(prefix="skmbatch_tmp_") as tmp, \
                patch.dict(os.environ, {"TMPDIR": tmp}), patch.object(tempfile, "tempdir", None):
            r = self._call("x", [{"action": "create", "content": SK.format(n="x"), "category": 5}])
            self.assertFalse(r["success"])
            self.assertIn("Category must be a string", r["error"])
            self.assertEqual(os.listdir(tmp), [])
        # empty / capped
        r = self._call("x", [])
        self.assertFalse(r["success"])
        r = self._call("x", [{"action": "patch"}] * 21)
        self.assertFalse(r["success"])
        self.assertIn("capped", r["error"])

    def test_intra_batch_conflict_guard(self):
        """Same-file double writes and post-edit full rewrites are always
        a confused plan under last-wins sequencing — rejected BEFORE any
        side effect. Patch chains and rewrite-first stay legal."""
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        # destructive op on an already-touched file: rejected — double
        # write, write+remove, patch-then-write, patch-then-remove, and a
        # path-spelling variant of the same file.
        self._call("probe", [{"action": "write_file",
                              "file_path": "references/c.md", "file_content": "seed"}])
        for ops in (
            [{"action": "write_file", "file_path": "references/a.md", "file_content": "1"},
             {"action": "write_file", "file_path": "references/a.md", "file_content": "2"}],
            [{"action": "write_file", "file_path": "references/b.md", "file_content": "x"},
             {"action": "remove_file", "file_path": "references/b.md"}],
            [{"action": "patch", "file_path": "references/c.md",
              "old_string": "seed", "new_string": "edited"},
             {"action": "write_file", "file_path": "references/c.md", "file_content": "CLOB"}],
            [{"action": "patch", "file_path": "references/c.md",
              "old_string": "seed", "new_string": "edited"},
             {"action": "remove_file", "file_path": "references/c.md"}],
            [{"action": "write_file", "file_path": "references/d.md", "file_content": "1"},
             {"action": "write_file", "file_path": "./references//d.md", "file_content": "2"}],
        ):
            r = self._call("probe", ops)
            self.assertFalse(r["success"], ops)
            self.assertIn("discard", r["error"])
        # ...and rejected pre-effect: c.md still holds its seed text.
        c_md = os.path.join(self.home, "skills", "probe", "references", "c.md")
        self.assertEqual(open(c_md).read(), "seed")
        # write-then-patch on one supporting file stays legal (additive).
        r = self._call("probe", [
            {"action": "write_file", "file_path": "references/e.md", "file_content": "base"},
            {"action": "patch", "file_path": "references/e.md",
             "old_string": "base", "new_string": "base+"},
        ])
        self.assertTrue(r["success"], r)
        # patch then full rewrite: rejected; rewrite-first: allowed
        r = self._call("probe", [
            {"action": "patch", "old_string": "Step 1.", "new_string": "P."},
            {"action": "patch", "content": SK.format(n="probe")},
        ])
        self.assertFalse(r["success"])
        self.assertIn("rewrite", r["error"])
        r = self._call("probe", [
            {"action": "patch", "content": SK.format(n="probe").replace("Step 1.", "F.")},
            {"action": "patch", "old_string": "F.", "new_string": "G."},
        ])
        self.assertTrue(r["success"], r)
        # patch chains stay legal
        r = self._call("probe", [
            {"action": "patch", "old_string": "G.", "new_string": "H."},
            {"action": "patch", "old_string": "H.", "new_string": "I."},
        ])
        self.assertTrue(r["success"], r)

    def test_cross_skill_batch_and_rollback(self):
        """Ops may target DIFFERENT skills; a late failure rolls back
        every touched skill, including removing a batch-created one — but a dir
        that pre-dated the batch (empty leftover create adopted) is never rmtree'd:
        every file the BATCH wrote there is undone, anything else survives."""
        self._call("alpha", [{"action": "create", "content": SK.format(n="alpha")}])
        gamma = os.path.join(self.home, "skills", "gamma")
        os.mkdir(gamma)  # empty pre-existing dir with no SKILL.md: create adopts it
        real_from = self.smt._skill_manage_from

        def drop_file_before_failing_op(payload, **kw):
            if payload.get("action") == "write_file":  # something lands mid-batch
                with open(os.path.join(gamma, "dropped.txt"), "w", encoding="utf-8") as fh:
                    fh.write("keep me")
            return real_from(payload, **kw)

        with patch.object(self.smt, "_skill_manage_from", side_effect=drop_file_before_failing_op):
            r = json.loads(self.smt.skill_manage(action="", name="", operations=[
                {"name": "alpha", "action": "patch",
                 "old_string": "Step 1.", "new_string": "Step A."},
                {"name": "beta", "action": "create", "content": SK.format(n="beta")},
                {"name": "gamma", "action": "create", "content": SK.format(n="gamma")},
                {"name": "gamma", "action": "write_file",
                 "file_path": "references/a.md", "file_content": "a"},
                {"name": "beta", "action": "write_file",
                 "file_path": "bad/nope.md", "file_content": "x"},
            ]))
        self.assertFalse(r["success"])
        self.assertEqual(r["failed_index"], 4)
        # alpha's patch undone; beta (batch-created) removed entirely.
        with open(os.path.join(self.home, "skills", "alpha", "SKILL.md"), encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn("Step 1.", content)
        self.assertNotIn("Step A.", content)
        self.assertFalse(os.path.exists(os.path.join(self.home, "skills", "beta")))
        # gamma pre-existed: SKILL.md and the batch's references/a.md are undone (with the
        # dir that held it); the dir and the foreign file survive.
        self.assertTrue(os.path.isdir(gamma))
        with open(os.path.join(gamma, "dropped.txt"), encoding="utf-8") as fh:
            self.assertEqual(fh.read(), "keep me")
        self.assertEqual(os.listdir(gamma), ["dropped.txt"])
        # Without a foreign file the adopted dir is left as create found it (empty -> gone),
        # so a retry create is not refused as "occupied".
        delta = os.path.join(self.home, "skills", "delta")
        os.mkdir(delta)
        r = self._call("delta", [
            {"action": "create", "content": SK.format(n="delta")},
            {"action": "write_file", "file_path": "references/a.md", "file_content": "a"},
            {"action": "write_file", "file_path": "bad/nope.md", "file_content": "x"},
        ])
        self.assertFalse(r["success"])
        self.assertFalse(os.path.exists(delta))
        r = self._call("delta", [{"action": "create", "content": SK.format(n="delta")}])
        self.assertTrue(r["success"], r)

    def test_failed_restore_never_destroys_the_skill(self):
        """Rollback used to rmtree the live skill directory BEFORE
        copytree restored the snapshot. When copytree failed (disk full,
        locked file) the except only appended a note and the finally then
        deleted the snapshot too: nothing survived. The broken state must
        be moved aside and only deleted once the restore succeeded."""
        from unittest.mock import patch as _patch

        import shutil as _shutil

        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        state = {"n": 0}
        real_copytree = _shutil.copytree

        def flaky_copytree(src, dst, *a, **k):
            state["n"] += 1
            if state["n"] == 2:  # call 1 snapshots, call 2 is the restore
                raise OSError("disk full")
            return real_copytree(src, dst, *a, **k)

        with _patch("shutil.copytree", side_effect=flaky_copytree):
            r = self._call("probe", [
                {"action": "patch",
                 "old_string": "Step 1.", "new_string": "Step ONE."},
                {"action": "write_file",
                 "file_path": "bad/nope.md", "file_content": "x"},
            ])
        self.assertFalse(r["success"], r)
        self.assertIn("ROLLBACK FAILED", r["error"])
        # The skill directory was NOT destroyed by the failed rollback:
        # the half applied state survives instead of nothing at all.
        skill_md = os.path.join(self.home, "skills", "probe", "SKILL.md")
        self.assertTrue(os.path.exists(skill_md))
        content = open(skill_md).read()
        self.assertIn("Step ONE.", content)

    def test_single_op_path_unchanged(self):
        self._call("probe", [{"action": "create", "content": SK.format(n="probe")}])
        raw = self.smt.skill_manage(
            action="patch", name="probe",
            old_string="Step 1.", new_string="Step 1 (single).",
        )
        self.assertTrue(json.loads(raw)["success"])

    def test_batch_stages_as_one_pending_write_when_gated(self):
        """Approval gate: the whole batch stages as ONE pending record, and
        apply_skill_pending replays it (operations key round-trips)."""
        from unittest.mock import patch as _patch

        class _Decision:
            allow = False
            blocked = False
            message = "staged for review"

        staged = {}

        def fake_stage_write(area, payload, summary=None, origin=None):
            staged.update(payload=payload, summary=summary)
            return {"id": "pend_1"}

        import approval.write_approval as wa

        with _patch.object(wa, "evaluate_gate", return_value=_Decision()), \
             _patch.object(wa, "stage_write", side_effect=fake_stage_write):
            r = self._call("probe", [
                {"action": "create", "content": SK.format(n="probe")},
                {"action": "write_file", "file_path": "references/a.md",
                 "file_content": "a"},
            ])
        self.assertTrue(r.get("staged"), r)
        self.assertEqual(staged["payload"]["action"], "batch")
        self.assertEqual(len(staged["payload"]["operations"]), 2)
        # Replay applies the batch (gate bypassed inside).
        out = json.loads(self.smt.apply_skill_pending(staged["payload"]))
        self.assertTrue(out["success"], out)
        self.assertEqual(out["operations_applied"], 2)


if __name__ == "__main__":
    unittest.main()
