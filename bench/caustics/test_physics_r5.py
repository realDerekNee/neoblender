"""Local checks for the R5 replay. Never invoke Blender or request GPU access."""

import contextlib
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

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

        def run_fake(worker, log, command, **settings):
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
                patch.object(r5, "capture", run_fake),
                contextlib.redirect_stdout(None),
            ):
                r5.render()
                self.assertEqual(events, ["enter", name, "Blender", "exit"])
                self.assertNotIn(name, run.quiet.ALLOWED)
                probe.write_text("changed")
                with self.assertRaisesRegex(ValueError, "Probe changed"):
                    r5.render()
                self.assertEqual(events[-2:], ["enter", "exit"])

    def test_quality_capture_still_checks_ownership_and_stops_on_reset(self):
        batch = Mock()
        batch.started = r5.time.monotonic()
        batch.before.return_value = "short"
        batch.high = {}
        child = Mock(returncode=0)
        child.communicate.return_value = ("line\n", "")
        with (
            TemporaryDirectory(dir=".") as d,
            patch.object(run.quiet, "lease", lambda: contextlib.nullcontext("current")),
            patch.object(run.quiet, "owns", return_value=True) as owns,
            patch.object(run.quiet, "render_job", return_value=contextlib.nullcontext(child)),
            patch.object(run.quiet, "stop_child", return_value=("", "err")) as stop,
        ):
            log = Path(d) / "test.log"
            args = [r5.BIN / "physics_probe"]
            self.assertEqual(r5.capture(batch, log, args), ["line"])
            batch.before.assert_called_once_with([str(args[0])])
            owns.assert_called_with("current")
            owns.return_value = False
            with self.assertRaisesRegex(RuntimeError, "Failed Metal"):
                r5.capture(batch, log, args)
            owns.return_value = True
            child.communicate.side_effect = subprocess.TimeoutExpired(args, 0.45, stderr=b"nb: Metal retry 1")
            with self.assertRaisesRegex(RuntimeError, "Stopped capture"):
                r5.capture(batch, log, args)
            stop.assert_called_once_with(child)
            with self.assertRaises(ValueError):
                r5.capture(batch, log, ["/not-an-audit-probe"])
