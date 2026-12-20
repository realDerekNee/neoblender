"""The worktree can have only one submitter. No real workspace tickets in these tests."""

import contextlib
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run


class TestRounds(unittest.TestCase):
    def test_budget_starts_after_admission_and_release_precedes_requeue(self):
        events = []
        clock = [0]

        @contextlib.contextmanager
        def ticket(cmd):
            events.append("wait")
            clock[0] += 1500
            events.append("in")
            try:
                yield
            finally:
                events.append("out")

        def render(args):
            events.append(args[0])
            clock[0] += int(args[1])
            return int(args[-1])

        with (
            TemporaryDirectory(dir=".") as d,
            patch.object(run, "work", Path(d)),
            patch.object(run.quiet, "gpu_lock", ticket),
            patch.object(run.quiet, "main", render),
            patch.object(run.time, "monotonic", lambda: clock[0]),
        ):
            with run.serial_worker() as worker, run.serial_worker() as nested:
                self.assertIs(nested, worker)
                for dt in (100, 80):
                    nested.render(["Blender", str(dt), "0"])
                nested.render(["gpu_bench", "8", "0"])
                nested.render(["Blender", "50", "0"])
                self.assertEqual(nested.render(["gpu_bench", "8", "75"]), 75)
                nested.render(["gpu_bench", "8", "0"])
            self.assertEqual(
                events,
                [
                    "wait",
                    "in",
                    "Blender",
                    "Blender",
                    "gpu_bench",
                    "out",
                    "wait",
                    "in",
                    "Blender",
                    "gpu_bench",
                    "out",
                    "wait",
                    "in",
                    "gpu_bench",
                    "out",
                ],
            )
            self.assertIsNone(run._worker)

    def test_watchdog_caps_the_round_and_leaves_shorter_timeouts_intact(self):
        clock = [0]
        limits = []

        def render(args):
            limits.append(int(os.environ["NB_BENCH_TIMEOUT_S"]))
            clock[0] += int(args[1])
            return int(args[2])

        with (
            TemporaryDirectory(dir=".") as d,
            patch.object(run, "work", Path(d)),
            patch.object(run.quiet, "gpu_lock", lambda cmd: contextlib.nullcontext()),
            patch.object(run.quiet, "main", render),
            patch.object(run.time, "monotonic", lambda: clock[0]),
            patch.dict(os.environ, NB_BENCH_TIMEOUT_S="1000"),
            run.serial_worker() as worker,
        ):
            worker.render(["Blender", "129", "0"])
            worker.render(["gpu_bench", "12", "0"])
            self.assertEqual(os.environ["NB_BENCH_TIMEOUT_S"], "1000")
            os.environ["NB_BENCH_TIMEOUT_S"] = "60"
            self.assertEqual(worker.render(["gpu_bench", "60", "124"]), 124)
            self.assertIsNone(worker.started)
            self.assertEqual(limits, [295, 166, 60])
            self.assertEqual(os.environ["NB_BENCH_TIMEOUT_S"], "60")
            del os.environ["NB_BENCH_TIMEOUT_S"]
            worker.render(["gpu_bench", "15", "0"])
            self.assertNotIn("NB_BENCH_TIMEOUT_S", os.environ)

    def test_a_second_process_cannot_submit_and_exceptions_free_admission(self):
        code = """import sys, fcntl
with open(sys.argv[1],"a") as f:
    try: fcntl.lockf(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(23)
"""
        with TemporaryDirectory(dir=".") as d, patch.object(run, "work", Path(d)):

            def other():
                return subprocess.run(
                    [sys.executable, "-c", code, Path(d) / "serial-worker"], check=False
                ).returncode

            with self.assertRaisesRegex(RuntimeError, "stop"), run.serial_worker():
                self.assertEqual(other(), 23)
                raise RuntimeError("stop")
            self.assertEqual(other(), 0)
            self.assertIsNone(run._worker)
