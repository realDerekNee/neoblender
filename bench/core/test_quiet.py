"""Lock preflight tests. Never query or launch a real renderer."""

import fcntl
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import quiet


class LeaseTest(unittest.TestCase):
    def test_turn_rechecks_competitors_and_ownership_before_every_launch(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
            patch.object(quiet, "competing", return_value=[]) as busy,
            patch.object(quiet.subprocess, "Popen") as launch,
            quiet.prepared_pid() as pid,
        ):
            with quiet.guarded_turn(pid) as (holder, counters):
                self.assertTrue(quiet.owns(holder))
                busy.return_value = [(123, "Blender")]
                self.assertEqual(quiet.run_locked([], {}, False, True, 1, holder, counters), 75)
                busy.return_value = []
                quiet.LOCK.rename(Path(tmp) / "old")
                quiet.LOCK.write_text("99999")
                self.assertEqual(quiet.run_locked([], {}, False, True, 1, holder, counters), 75)
            launch.assert_not_called()
            self.assertEqual(quiet.LOCK.read_text(), "99999")

    def test_nice_only_wraps_validated_workers(self):
        with patch.object(quiet, "run_guarded", return_value=0) as worker:
            for invalid in [-1, 20, True, 1.5]:
                with self.assertRaises(ValueError):
                    quiet.main(["Blender"], worker_nice=invalid)
            with self.assertRaises(ValueError):
                quiet.main(["nice", "Blender"], worker_nice=12)
            worker.assert_not_called()
            quiet.main(["Blender", "-b"], worker_nice=12)
            self.assertEqual(worker.call_args.args[0], ["/usr/bin/nice", "-n", "12", "Blender", "-b"])
            quiet.main(["Blender", "-b"])
            self.assertEqual(worker.call_args.args[0], ["Blender", "-b"])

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
            patch.object(quiet.subprocess, "check_output", side_effect=AssertionError),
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

    def test_only_the_lock_matters_and_the_lease_is_bounded(self):
        import sys
        from unittest.mock import MagicMock

        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
            patch.object(quiet.subprocess, "check_output", side_effect=AssertionError),
            quiet.prepared_pid() as pid,
        ):
            self.assertEqual(quiet.run_guarded([sys.executable, "-c", "pass"], os.environ, False, True, 30, pid), 0)
            self.assertFalse(quiet.LOCK.exists())
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "LOCK", Path(tmp) / "test.lock"),
            patch.object(quiet.time, "monotonic", side_effect=[100, 671]),
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(quiet,"stop_child", return_value=("", "")) as stop,
            quiet.prepared_pid() as pid,
        ):
            job = MagicMock()
            job.communicate.side_effect = quiet.subprocess.TimeoutExpired("gpu_bench", 1)
            launch.return_value.__enter__.return_value = job
            self.assertEqual(quiet.run_guarded(["gpu_bench"],{},False,True,3600,pid),124)
            stop.assert_called_once_with(job, group=True)
            self.assertFalse(quiet.LOCK.exists())


if __name__ == "__main__":
    unittest.main()
