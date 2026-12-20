"""Lock preflight tests. Never query or launch a real renderer."""

import json
import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import quiet


class LeaseTest(unittest.TestCase):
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

        for value in (patch.object(quiet, "LOCK", self.path), patch.object(quiet, "gpu_lock", shared)):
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
