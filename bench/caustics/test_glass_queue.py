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
from glass_proof import leases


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

    def test_shared_log_only_counts_completed_matching_serial_rounds(self):
        start = "2026-12-19 18:46:10  take  nb-caustics  pid 51  等了 1m02s  nb-caustics serial batch 1"
        end = "2026-12-19 18:50:15  free  nb-caustics  pid 51  拿了 4m05s  nb-caustics serial batch 1"
        seq = [start.replace("nb-caustics", "elsewhere"), start.replace("serial batch", "old"), start, end]
        (record,) = list(leases(seq, "2026-12-19"))
        self.assertEqual(record["elapsed_sec_rounded"], 245)
        self.assertEqual(record["fifo_wait"], "1m02s")
        for bad in [[start, start], [start], [end], [start, end.replace("pid 51", "pid 52")]]:
            with self.assertRaises(ValueError):
                list(leases(bad, "2026-12-19"))

    def test_grace_never_accepts_a_collision_or_retries_a_device_error(self):
        for exits,pauses in (([75, 75, 75, 75],3),([76],0),([124],0),([75, 0, 76],1)):
            with (
                patch.object(run.quiet,"gpu_lock",side_effect=lambda cmd: contextlib.nullcontext()) as admission,
                patch.object(run.quiet,"lease",side_effect=lambda: contextlib.nullcontext(object())),
                patch.object(run.quiet,"owns",return_value=True),
                patch.object(run.quiet,"main",side_effect=exits) as main,
                patch.object(run.time,"sleep") as wait,
            ):
                w=run.GpuRounds()
                w.single_round=True
                w.contention_grace=3
                self.assertEqual([w.render(["gpu_bench"]) for _ in exits],exits)
                self.assertIsNone(w.started)
                self.assertEqual(wait.call_count,pauses)
                self.assertEqual(main.call_count,len(exits))
                self.assertEqual(admission.call_count,1)
                with self.assertRaises(SystemExit):
                    w.before(["gpu_bench"])
                self.assertEqual(admission.call_count,1)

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

    def test_cpu_references_use_one_fifo_ticket_each_even_after_failure(self):
        events = []

        @contextlib.contextmanager
        def ticket(cmd):
            events.append("take")
            try:
                yield
            finally:
                events.append("release")

        def draw(argv, **kwargs):
            self.assertEqual(kwargs["env"]["NB_REFERENCE_PARENT"], str(os.getpid()))
            self.assertLessEqual(kwargs["timeout"], 290)
            events.append("draw")
            if argv[-2].startswith("filmring"):
                raise subprocess.TimeoutExpired(argv, 290)

        with TemporaryDirectory(dir=".") as d, patch.object(run,"work",Path(d)), \
             patch.object(run.quiet,"gpu_lock",side_effect=ticket), \
             patch.object(run.quiet,"lease",side_effect=lambda: contextlib.nullcontext(1)), \
             patch.object(run.quiet,"owns",return_value=True), patch.object(subprocess,"run",side_effect=draw):
            cmd = [run.blender,run.here/"glass_cycles.py","filmcaskcpu001","128_8101046_0x768"]
            log = Path(d)/"cpu.log"
            run.cpu_reference(log,cmd)
            cmd[-2]="filmringcpu"
            self.assertRaises(subprocess.TimeoutExpired,run.cpu_reference,log,cmd)
            self.assertEqual(events,["take","draw","release"]*2)
            self.assertIsNone(run._worker)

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
