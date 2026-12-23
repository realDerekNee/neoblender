"""Test the queue adapter without touching the Mac GPU queue."""

import json
from types import SimpleNamespace
import os
import signal
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock, patch

import quiet


class MemoryTest(unittest.TestCase):
    def test_query_only_and_fail_closed(self):
        msg = "The system has 68719476736 bytes.\nSystem-wide memory free percentage: 61%\n"
        with patch.object(quiet.subprocess, "check_output", side_effect=[msg, "", OSError()]) as read:
            self.assertEqual(quiet.available_percent(), 61)
            self.assertEqual(quiet.available_percent(), 0)
            self.assertEqual(quiet.available_percent(), 0)
            read.assert_called_with(["/usr/bin/memory_pressure", "-Q"], timeout=2, text=True)

    def test_reserve_is_checked_at_launch_and_monitored_while_active(self):
        with (
            patch.object(quiet, "owns", return_value=True),
            patch.object(quiet, "competing", return_value=[]),
            patch.object(quiet, "available_percent", side_effect=[54, 55, 49]),
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(quiet.time, "monotonic", side_effect=[0, 0, 2, 2]),
            patch.object(quiet, "stop_child") as stop,
        ):
            args = (["gpu_bench"], {"NB_MIN_FREE_PERCENT": "50"}, False, True, 55, object(), {})
            self.assertEqual(quiet.run_locked(*args), 77)
            launch.assert_not_called()
            job = launch.return_value.__enter__.return_value
            job.communicate.side_effect = quiet.subprocess.TimeoutExpired("gpu_bench", 1)
            self.assertEqual(quiet.run_locked(*args), 77)
            stop.assert_called_once_with(job)


class DiskTest(unittest.TestCase):
    def test_disk_floor_is_checked_at_start_and_while_active(self):
        sizes = [SimpleNamespace(free=n * 2**20) for n in (2000, 2700, 2303)]
        with (
            patch.object(quiet, "owns", return_value=True),
            patch.object(quiet, "competing", return_value=[]),
            patch("shutil.disk_usage", side_effect=sizes),
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(quiet, "stop_child") as stop,
        ):
            args = (["volume_frames"], {"NB_BENCH_MIN_DISK_MIB": "2304"}, False, True, 55, object(), {})
            job = launch.return_value.__enter__.return_value
            job.communicate.return_value = ("", "")
            self.assertEqual(quiet.run_locked(*args), 77)
            launch.assert_not_called()
            job.communicate.side_effect = quiet.subprocess.TimeoutExpired("volume_frames", 1)
            self.assertEqual(quiet.run_locked(*args), 77)
            stop.assert_called_once_with(job)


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

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(tmp.cleanup)
        self.events = []
        for guard in (
            patch.object(quiet, "LOCK", Path(tmp.name) / "test.lock"),
            patch.object(quiet, "shared_queue", self.queue),
            patch.object(quiet, "competing", return_value=[]),
            patch.object(quiet.subprocess, "check_output", side_effect=AssertionError),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    @contextmanager
    def queue(self):
        self.events.append("enter")
        quiet.LOCK.write_text(str(os.getpid()))
        try:
            yield
        finally:
            self.events.append("exit")

    def test_new_entry_only_after_previous_exit_and_cooldown(self):
        with (
            patch.object(
                quiet.time,
                "monotonic_ns",
                side_effect=[10, 20, 5_000_000_020, 31_000_000_000, 32_000_000_000],
            ),
            patch.object(quiet.time, "sleep", side_effect=self.events.append),
        ):
            with quiet.gpu_turn():
                self.events.append("first")
            with quiet.gpu_turn():
                self.events.append("second")
        self.assertEqual(
            self.events, ["enter", "first", "exit", 25.0, "enter", "second", "exit"]
        )
        last = quiet.turn_log().read_text().splitlines()[-1].split()
        self.assertEqual(last[:2], ["31000000000", "32000000000"])
        self.assertEqual(last[3], str(os.getpid()))

    def test_stale_local_receipt_waits_outside_queue(self):
        quiet.turn_log().write_text("active\n")
        with (
            patch.object(quiet.time, "sleep", side_effect=self.events.append),
            quiet.gpu_turn(),
        ):
            self.assertEqual(self.events, [30.0, "enter"])

    def test_cancelled_queue_has_no_lease_or_fallback(self):
        with (
            patch.object(quiet, "shared_queue", side_effect=KeyboardInterrupt) as queue,
            patch.object(quiet.subprocess, "Popen") as launch,
            self.assertRaises(KeyboardInterrupt),
        ):
            quiet.main(["gpu_bench"])
        queue.assert_called_once()
        launch.assert_not_called()
        self.assertEqual(quiet.turn_log().read_bytes(), b"")

    def test_exception_releases_and_records_cooldown(self):
        with self.assertRaises(InterruptedError), quiet.gpu_turn():
            raise InterruptedError
        self.assertEqual(self.events, ["enter", "exit"])
        self.assertTrue(quiet.turn_log().read_text().endswith(f" {os.getpid()}\n"))

    def test_foreign_pid_invalidates_timing_without_removing_file(self):
        def change_owner(**kwargs):
            quiet.LOCK.write_text("12345678")
            return ("invalid timing", "")

        with patch.object(quiet.subprocess, "Popen") as launch:
            launch.return_value.__enter__.return_value.communicate.side_effect = (
                change_owner
            )
            self.assertEqual(quiet.main(["gpu_bench"]), 75)
        self.assertEqual(quiet.LOCK.read_text(), "12345678")
        self.assertEqual(self.events, ["enter", "exit"])

    def test_real_child(self):
        self.assertEqual(
            quiet.run_guarded(
                [sys.executable, "-c", "pass"], os.environ, False, True, 30
            ),
            0,
        )
        self.assertEqual(self.events, ["enter", "exit"])

    def test_recovery_is_not_a_benchmark(self):
        diagnostics = "nb: Metal retry 1/1, restarting at sample 0"
        self.assertEqual(quiet.discard_reason(diagnostics), "Metal retry")
        self.assertIsNone(quiet.discard_reason(diagnostics, test_binary=True))
        self.assertEqual(
            quiet.discard_reason("GPU path tracer unavailable", True), "GPU fallback"
        )

    def test_unsmoothed_fallback_is_not_a_valid_timing(self):
        self.assertEqual(
            quiet.discard_reason(
                "nb: residual filter failed, preserving original OIDN output"
            ),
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
        with (
            patch.dict(quiet.os.environ, {"NB_BENCH_STOP_ON_RESET": "1"}),
            patch.object(quiet.subprocess, "Popen") as launch,
        ):
            job = MagicMock()
            job.communicate.return_value = (
                "",
                "nb: Metal retry 1/1, restarting at sample 13",
            )
            launch.return_value.__enter__.return_value = job
            self.assertEqual(quiet.main(["gpu_bench"]), 76)
            launch.assert_called_once()

    def test_timeout_only_stops_the_benchmark_child(self):
        from unittest.mock import Mock

        child = Mock()
        child.communicate.side_effect = [
            quiet.subprocess.TimeoutExpired("gpu_bench", 2),
            ("", "stopped"),
        ]
        self.assertEqual(quiet.stop_child(child), ("", "stopped"))
        child.terminate.assert_called_once()
        child.kill.assert_called_once()

    def test_timeout_capped_at_570s_inside_queue(self):
        with (
            patch.object(quiet.time, "monotonic", side_effect=[100, 671]),
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(quiet, "stop_child", return_value=("", "")) as stop,
        ):
            job = MagicMock()
            job.communicate.side_effect = quiet.subprocess.TimeoutExpired(
                "gpu_bench", 1
            )
            launch.return_value.__enter__.return_value = job
            self.assertEqual(
                quiet.run_guarded(["gpu_bench"], {}, False, True, 3600), 124
            )
            stop.assert_called_once_with(job, group=True)
        self.assertEqual(self.events, ["enter", "exit"])

    def test_term_stops_child_before_release_and_restores_handler(self):
        def terminate(**_kwargs):
            handler = signal.getsignal(signal.SIGTERM)
            self.assertTrue(callable(handler))
            handler(signal.SIGTERM, None)

        previous = signal.getsignal(signal.SIGTERM)
        if previous != signal.SIG_DFL:
            self.skipTest("test runner handles SIGTERM")
        with (
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(
                quiet,
                "stop_child",
                side_effect=lambda *a, **k: self.events.append("stop"),
            ),
            self.assertRaises(SystemExit) as cancelled,
        ):
            launch.return_value.__enter__.return_value.communicate.side_effect = (
                terminate
            )
            quiet.main(["gpu_bench"])
        self.assertEqual(cancelled.exception.code, 128 + signal.SIGTERM)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
        self.assertEqual(self.events, ["enter", "stop", "exit"])

    def test_interrupted_job_is_stopped_before_release(self):
        with (
            patch.object(quiet.subprocess, "Popen") as launch,
            patch.object(
                quiet,
                "stop_child",
                side_effect=lambda *a, **k: self.events.append("stop"),
            ),
            self.assertRaises(KeyboardInterrupt),
        ):
            launch.return_value.__enter__.return_value.communicate.side_effect = (
                KeyboardInterrupt
            )
            quiet.main(["gpu_bench"])
        self.assertEqual(self.events, ["enter", "stop", "exit"])


class TeamHelperTest(unittest.TestCase):
    def test_missing_queue_fails_closed(self):
        with (
            tempfile.TemporaryDirectory(dir=".") as tmp,
            patch.object(quiet, "TOOLS", Path(tmp)),
            self.assertRaises(FileNotFoundError),
        ):
            quiet.shared_queue()

    def test_adapter_delegates_once(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            tools = Path(tmp)
            script = tools / "gpu_lock.py"
            script.touch()
            helper = MagicMock(
                __file__=str(script),
                LOCK=str(quiet.LOCK),
                QDIR=str(quiet.ROOT / ".gpu-queue"),
            )
            before = sys.path[:]
            with (
                patch.dict(sys.modules, {"gpu_lock": helper}),
                patch.object(quiet, "TOOLS", tools),
            ):
                with quiet.shared_queue():
                    helper.gpu_lock.return_value.__enter__.assert_called_once()
                helper.gpu_lock.return_value.__exit__.assert_called_once()
                helper.gpu_lock.assert_called_once_with()
                helper.QDIR = str(tools)
                with self.assertRaises(RuntimeError):
                    quiet.shared_queue()
                helper.gpu_lock.assert_called_once()
            self.assertEqual(sys.path, before)




class SerialLeaseTest(unittest.TestCase):
    """Use a private file as the queue's read-only receipt. Never touch the live queue."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(dir=".")
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "receipt"
        self.path.write_text(str(os.getpid()))
        self.events = []

        @contextmanager
        def shared():
            self.events.append("enter")
            try:
                yield
            finally:
                self.events.append("exit")

        for value in (patch.object(quiet, "LOCK", self.path), patch.object(quiet, "shared_queue", shared)):
            value.start()
            self.addCleanup(value.stop)

    def test_each_job_joins_and_leaves_once(self):
        for _ in range(2):
            with quiet.lease() as holder:
                self.assertTrue(quiet.owns(holder))
                self.assertFalse(holder.writable())
        self.assertEqual(self.events, ["enter", "exit", "enter", "exit"])
        self.assertTrue(self.path.is_file())

    def test_replacement_is_only_observed(self):
        with quiet.lease() as holder:
            self.path.rename(self.path.with_suffix(".previous"))
            self.path.write_text("99999999")
            self.assertFalse(quiet.owns(holder))
        self.assertEqual(self.path.read_text(), "99999999")
        self.assertEqual(self.events, ["enter", "exit"])

    def test_wrong_pid_aborts_without_touching_the_file(self):
        self.path.write_text("99999999")
        with self.assertRaises(RuntimeError), quiet.lease():
            self.fail("mismatched PID")
        self.assertEqual(self.events, ["enter", "exit"])
        self.assertEqual(self.path.read_text(), "99999999")

    def test_preflight_collision_leaves_queue_without_launching(self):
        with (
            patch.object(quiet, "competing", return_value=[("1", "Blender")]),
            patch.object(quiet.subprocess, "Popen") as child,
        ):
            self.assertEqual(quiet.main(["gpu_bench"]), 75)
            child.assert_not_called()
        self.assertEqual(self.events, ["enter", "exit"])

    def test_cancelled_render_is_reaped_before_shared_release(self):
        with patch.object(quiet.subprocess, "Popen") as mock_child:
            child = mock_child.return_value.__enter__.return_value
            child.poll.return_value = None
            child.terminate.side_effect = lambda: self.events.append("terminate")

            def finish(timeout):
                self.events.append("reaped")
                return "", ""

            child.communicate.side_effect = finish
            with self.assertRaises(KeyboardInterrupt), quiet.lease(), quiet.render_job(["gpu_bench"], {}):
                raise KeyboardInterrupt
            self.assertEqual(self.events, ["enter", "terminate", "reaped", "exit"])
            child.kill.assert_not_called()

    def test_interrupt_returns_ownership_to_shared_helper(self):
        with self.assertRaises(KeyboardInterrupt), quiet.lease():
            raise KeyboardInterrupt
        self.assertEqual(self.events, ["enter", "exit"])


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

    def test_strict_reset_is_not_requeued(self):
        from contextlib import nullcontext
        from unittest.mock import MagicMock

        with (
            patch.dict(quiet.os.environ, {"NB_BENCH_STOP_ON_RESET": "1"}),
            patch.object(quiet, "available_percent", return_value=85),
            patch.object(quiet, "competing", return_value=[]),
            patch.object(quiet, "gpu_turn", return_value=nullcontext(object())),
            patch.object(quiet, "LOCK", MagicMock()),
            patch.object(quiet.LOCK, "read_text", return_value=str(os.getpid())),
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
