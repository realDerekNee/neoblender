"""Lock preflight tests. Never query or launch a real renderer."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import quiet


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
