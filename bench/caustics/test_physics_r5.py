"""Local checks for the R5 replay. Never invoke Blender or request GPU access."""

import contextlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import physics_r5 as r5
import run


class ReplayTests(unittest.TestCase):
    def test_only_the_physics_profile_and_completed_unranked_replay_qualify(self):
        with TemporaryDirectory(dir=".") as directory:
            base = Path(directory)
            replay = dict(passed=True, rows=[{}, {}, {}], speedup=None)
            title = "profile,common,stress,lamp_passed\nproduct,45,6,True\n"
            for row in ("physics,45,6,True", "physics,44,6,True", "physics,45,5,True", "physics,45,6,False"):
                (base / "summary.csv").write_text(title + row + "\n")
                self.assertEqual(r5.qualified(base, replay), row == "physics,45,6,True")
                for overrides in (dict(passed=False), dict(rows=[{}, {}]), dict(speedup=10)):
                    self.assertFalse(r5.qualified(base, dict(replay, **overrides)))

    def test_changed_evidence_is_not_overwritten(self):
        with TemporaryDirectory(dir=".") as directory:
            dest = Path(directory) / "frame.json"
            r5.put(dest, dict(seed=13))
            r5.put(dest, dict(seed=13))
            with self.assertRaises(ValueError):
                r5.put(dest, dict(seed=37))
            self.assertEqual(r5.read(dest), dict(seed=13))

    def test_shared_submitter_for_probe_and_blender(self):
        events = []

        @contextlib.contextmanager
        def worker():
            events.append("enter")
            try:
                yield
            finally:
                events.append("exit")

        def run_fake(log, command, **settings):
            events.append(Path(command[0]).name)
            log.write_text("mock")
            return [json.dumps(dict(device="metal"))]

        with TemporaryDirectory(dir=".") as directory:
            d = Path(directory).resolve()
            name, revision = r5.SOURCES["ported"]
            probe = d / name
            probe.write_text("mock")
            script = d / "paired_cycles.py"
            script.write_text("mock")
            r5.put(d / "formal/freeze.json", {"suite": {script.name: r5.sha(script)}})
            rec = dict(revision=revision, probe_sha256=r5.sha(probe))
            jobs = [dict(probe="ported", path="neo"), dict(path="cycles")]
            r5.put(d / "jobs.json", dict(records=dict(ported=rec), suite=r5.SUITE, draw=r5.DRAW, jobs=jobs))
            r5.put(d / "neo/settings.json", {})
            (d / "cycles").mkdir()
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.multiple(r5, OUT=d, AUDIT=d, REPO=Path.cwd(), BIN=d),
                patch.object(run, "serial_worker", worker),
                patch.object(run, "guarded", run_fake),
                contextlib.redirect_stdout(None),
            ):
                r5.render()
                self.assertEqual(events, ["enter", name, "Blender", "exit"])
                self.assertNotIn(name, run.quiet.ALLOWED)
                probe.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Probe changed"):
                    r5.render()
                self.assertEqual(events[-2:], ["enter", "exit"])
