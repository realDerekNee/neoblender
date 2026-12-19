"""Lock preflight tests. Never query or launch a real renderer."""

import fcntl
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import quiet


class LeaseTest(unittest.TestCase):
    def test_waiter_prepares_off_lock_and_can_retry_after_handoff(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
            patch.object(quiet.time, "monotonic_ns", return_value=1_000_000_000) as clock,
        ):
            with quiet.prepared_pid() as candidate:
                self.assertFalse(quiet.LOCK.exists())
                with quiet.lease() as existing:
                    with quiet.lease(candidate) as second:
                        self.assertIsNone(second)
                    self.assertTrue(quiet.owns(existing))
                self.assertFalse(quiet.LOCK.exists())
                clock.return_value = 30_999_999_999
                with quiet.lease(candidate) as early:
                    self.assertIsNone(early)
                    self.assertFalse(quiet.LOCK.exists())
                clock.return_value = 31_000_000_000
                with quiet.lease(candidate) as acquired:
                    self.assertTrue(quiet.owns(acquired))
                self.assertFalse(quiet.LOCK.exists())
            self.assertFalse(Path(candidate.name).exists())

    def test_aborted_jobs_cool_down_and_foreign_work_can_run_during_the_pause(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
            patch.object(quiet.time, "monotonic_ns", return_value=1_000_000_000) as clock,
        ):
            with self.assertRaises(InterruptedError), quiet.lease() as held:
                self.assertTrue(quiet.owns(held))
                clock.return_value = 26_000_000_000
                raise InterruptedError()
            self.assertFalse(quiet.LOCK.exists())
            with quiet._publish() as foreign:
                self.assertTrue(quiet.owns(foreign))
                with quiet.lease() as early:
                    self.assertIsNone(early)
            clock.return_value = 55_999_999_999
            with patch.object(quiet, "_publish", side_effect=AssertionError), quiet.lease() as early:
                self.assertIsNone(early)
            clock.return_value += 1
            with quiet.lease() as next_job:
                self.assertTrue(quiet.owns(next_job))

    def test_new_process_respects_same_release(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory(dir=".") as tmp, patch.object(quiet, "LOCK", Path(tmp).resolve() / "test.lock"):
            with quiet.lease() as holder:
                self.assertTrue(quiet.owns(holder))
            subprocess.run(
                [sys.executable, "-c", "import quiet\nwith quiet.lease() as h: assert h is None and not quiet.LOCK.exists()"],
                cwd=Path(__file__).resolve().parent,
                env=dict(os.environ, NB_BENCH_LOCK=str(quiet.LOCK)),
                check=True,
            )

    def test_flock_and_shlock_interop(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
        ):
            with quiet.lease() as holder:
                self.assertTrue(quiet.owns(holder))
                with quiet.LOCK.open("rb") as other, self.assertRaises(BlockingIOError):
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with quiet.lease() as second:
                    self.assertIsNone(second)
                check = quiet.subprocess.run(
                    ["shlock", "-p", str(os.getpid()), "-f", quiet.LOCK], check=False
                )
                self.assertNotEqual(check.returncode, 0)
            self.assertFalse(quiet.LOCK.exists())

    def test_do_not_unlink_replacement(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
        ):
            with quiet.lease() as holder:
                quiet.LOCK.rename(Path(tmp) / "old")
                quiet.LOCK.write_text(str(os.getpid()))
                self.assertFalse(quiet.owns(holder))
            self.assertTrue(quiet.LOCK.exists())

    def test_leave_foreign_pid_alone(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
        ):
            quiet.LOCK.write_text(str(os.getpid()))
            with quiet.lease() as holder:
                self.assertIsNone(holder)
            self.assertEqual(quiet.LOCK.read_text(), str(os.getpid()))


class GuardTest(unittest.TestCase):
    def setUp(self):
        self.exe = "/trusted/bin/neoblender"
        self.procs = f"42 1 {self.exe}\n"
        self.child = SimpleNamespace(pid=81)
        self.status = {"running": True, "ready": True, "busy": False, "pid": 42, "served": 4, "idle_s": 100}
        self.counters = {}
        env = patch.dict(os.environ, NB_BENCH_DAEMON=self.exe)
        env.start()
        self.addCleanup(env.stop)
        run = patch.object(quiet.subprocess, "check_output", side_effect=self.answer)
        self.run = run.start()
        self.addCleanup(run.stop)

    def answer(self, args, **_kwargs):
        if args[0] == "ps":
            return self.procs
        self.assertEqual(args, [self.exe, "daemon", "status", "--json"])
        return json.dumps({"daemon": self.status})

    def test_lock_handoff_requires_exit(self):
        with patch.object(quiet.os, "getpgid", side_effect=[ProcessLookupError(), 11, PermissionError()]):
            self.assertTrue(quiet.departed([("42", "Blender")]))
            self.assertFalse(quiet.departed([("43", "Blender")]))
            self.assertFalse(quiet.departed([("44", "Blender")]))

    def test_recovery_is_not_a_benchmark(self):
        diagnostics = "nb: Metal retry 1/1, restarting at sample 0"
        self.assertEqual(quiet.discard_reason(diagnostics), "Metal retry")
        self.assertIsNone(quiet.discard_reason(diagnostics, test_binary=True))
        self.assertEqual(quiet.discard_reason("GPU path tracer unavailable", True), "GPU fallback")

    def test_unsmoothed_fallback_is_not_a_valid_timing(self):
        self.assertEqual(
            quiet.discard_reason("nb: residual filter failed, preserving original OIDN output"),
            "residual filter fallback",
        )

    def test_victim_callbacks_also_invalidate_measurements(self):
        for error in (
            "Metal (00000003:kIOGPUCommandBufferCallbackErrorHang)",
            "Discarded (00000005:kIOGPUCommandBufferCallbackErrorInnocentVictim)",
            "Error Domain=MTLCommandBufferErrorDomain Code=1",
        ):
            self.assertEqual(quiet.discard_reason(error), "Metal command buffer error")

    def test_strict_reset_is_not_requeued(self):
        from contextlib import nullcontext
        from unittest.mock import MagicMock

        with (
            patch.dict(quiet.os.environ, {"NB_BENCH_STOP_ON_RESET": "1"}),
            patch.object(quiet, "competing", return_value=[]),
            patch.object(quiet, "lease", return_value=nullcontext(object())),
            patch.object(quiet, "owns", return_value=True),
            patch.object(quiet.subprocess, "Popen") as launch,
        ):
            job = MagicMock()
            job.communicate.return_value = ("", "nb: Metal retry 1/1, restarting at sample 13")
            launch.return_value.__enter__.return_value = job
            self.assertEqual(quiet.main(["gpu_bench"]), 76)
            launch.assert_called_once()

    def test_timeout_only_stops_the_benchmark_child(self):
        from unittest.mock import Mock

        child = Mock()
        child.communicate.side_effect = [quiet.subprocess.TimeoutExpired("gpu_bench", 2), ("", "stopped")]
        self.assertEqual(quiet.stop_child(child), ("", "stopped"))
        child.terminate.assert_called_once()
        child.kill.assert_called_once()

    def test_counter_change_invalidates_even_if_already_idle(self):
        self.assertFalse(quiet.competing(counters=self.counters))
        self.procs += "81 12 /trusted/bin/gpu_bench\n"
        self.assertFalse(quiet.competing(self.child, self.counters))
        self.status["served"] += 1
        self.assertTrue(quiet.competing(self.child, self.counters))

    def test_unknown_executable_or_foreground_is_never_queried(self):
        self.procs = f"45 1 /other/neoblender\n46 12 {self.exe}\n"
        self.assertEqual(len(quiet.competing()), 2)
        self.run.assert_called_once()

    def test_unready_busy_replaced_and_vanished(self):
        self.assertFalse(quiet.competing(counters=self.counters))
        for field, value in {"busy": True, "ready": False, "idle_s": 0.1, "pid": 80}.items():
            with patch.dict(self.status, {field: value}):
                self.assertTrue(quiet.competing(self.child, self.counters))
        self.procs = ""
        self.assertTrue(quiet.competing(self.child, self.counters))

    def test_service_that_appears_mid_sample_is_not_ignored(self):
        self.assertTrue(quiet.competing(self.child, {}))


if __name__ == "__main__":
    unittest.main()
