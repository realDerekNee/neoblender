"""R27 scheduling tests with fake leases, never opens a held project."""
from pathlib import Path
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import plan
import references
import run


class Resume(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.suite = plan.sequence()
        self.rev = "a"*40
        self.args = run.arguments(["suite", "--freeze", self.rev, "--output", str(self.root)])
        self.calls = []
        self.missing = {"spring": ["spring-000"], "film": ["film-040", "film-180"]}
        self.failure = set()

        def probes(*args):
            plan.write(self.root/"physical.json", {"run": "no real GPU"})

        def measured(job, *args):
            name = job["id"]
            self.calls.append(name)
            if name in self.failure:
                raise ValueError("unavailable control")
            plan.write(self.root/name/"done.json", {})

        for mocker in (
            patch.dict(os.environ, {}),
            patch.object(run, "run_job", side_effect=measured),
            patch.object(run, "machine_info", return_value={"machine": "one"}),
            patch.object(run, "Queue"),
            patch.object(run, "timing_preflight", return_value=({}, {"devices":["test"]})),
            patch.object(run.audit, "run", side_effect=probes),
            patch.object(run, "result", return_value=dict(quality=False, ratio=None, reason="measured")),
            patch.object(references, "missing_entries", side_effect=lambda opt,jobs,m: self.missing.get(jobs[0]["id"], [])),
            patch("shutil.disk_usage", return_value=SimpleNamespace(free=50*run.GIB)),
        ):
            mocker.start()
            self.addCleanup(mocker.stop)

    def execute(self):
        run.execute(self.args, self.suite, self.rev, {}, {})

    def hold(self):
        self.args.action = "holdout"
        self.args.holdouts = self.root/"sealed"
        self.execute()

    def test_only_missing_jobs_are_replayed_and_never_counted_as_scores(self):
        self.execute()
        self.assertEqual(len(self.calls), 12)
        scores = plan.data(self.root/"SCORES.json")
        self.assertEqual({r["scene"] for r in scores["scenes"]
                          if r["reason"]=="待参考" and r["ratio"] is None}, set(self.missing))
        self.assertNotIn("geomean", scores["groups"]["development14"])
        self.assertIn("待参考", (self.root/"SCORES.md").read_text())
        self.assertFalse((self.root/"spring").exists() or (self.root/"film").exists())
        receipt = (self.root/"run.json").read_bytes()
        del self.missing["spring"]
        self.execute()
        self.assertEqual(self.calls[12:], ["spring"])
        self.assertFalse((self.root/"pending/spring.json").exists())
        self.missing.clear()
        self.execute()
        self.execute()
        self.assertEqual(self.calls[12:], ["spring", "film"])
        self.assertEqual(receipt, (self.root/"run.json").read_bytes())

    def test_unfinished_movie_does_not_block_holdouts_or_allow_retiming(self):
        self.args.stills_only = True
        self.failure.add("monster")
        self.execute()
        self.assertFalse((self.root/"film").exists())
        self.args.stills_only = False
        (self.root/"film").mkdir()
        self.hold()
        self.hold()
        self.assertEqual(self.calls[12:], [j["id"] for j in self.suite["holdout"]])
        self.assertEqual(self.calls.count("monster"), 1)
        self.args.action = "suite"
        with self.assertRaisesRegex(ValueError, "partial prior job"):
            self.execute()

    def test_missing_or_foreign_reason_cannot_unlock_holdouts(self):
        self.execute()
        path = self.root/"pending/spring.json"
        original = plan.data(path)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "missing still result"):
            self.hold()
        for wrong in (dict(run="foreign"), dict(job="other"), dict(missing=["film-040"]), dict(missing=[])):
            plan.write(path, dict(original, **wrong))
            with self.assertRaisesRegex(ValueError, "invalid pending"):
                self.hold()
        self.assertEqual(len(self.calls), 12)

    def test_reason_must_be_nonempty_and_bound_to_same_still(self):
        self.failure.add("monster")
        self.execute()
        path = self.root/"monster/failure.json"
        original = plan.data(path)
        for wrong in (dict(run="foreign"), dict(job="other"), dict(error=" ")):
            plan.write(path, dict(original, **wrong))
            with self.assertRaisesRegex(ValueError, "bound failure"):
                self.hold()

    def test_frozen_identity_and_device_stop_apply_to_both_stages(self):
        self.execute()
        self.args.freeze = "b"*40
        for stage in (self.execute, self.hold):
            with self.assertRaisesRegex(ValueError, "freeze id mismatch"):
                stage()
        self.args.freeze = self.rev
        self.args.action = "suite"
        with patch.object(run, "machine_info", return_value={"machine": "other"}):
            with self.assertRaisesRegex(ValueError, "mixed hosts"):
                self.execute()
        plan.write(self.root/"STOP.json", {})
        for stage in (self.execute, self.hold):
            with self.assertRaisesRegex(ValueError, "device stop"):
                stage()
        self.assertEqual(len(self.calls), 12)
