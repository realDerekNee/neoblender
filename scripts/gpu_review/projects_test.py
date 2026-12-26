"""Pure project runner checks. No Blender, assembly, queue or rendering."""
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import projects
from release_policy import camera_parameters


class ProjectTests(unittest.TestCase):
    device = "Apple M5 Max (GPU - 40 cores)"
    log = ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple M5 Max registry=123456789\n"
           "NB_REVIEW_COMMANDS count=79 peak_ms=4.984 submitted=79\n")

    def test_guard(self):
        receipt = projects.guard(self.log * 2, 2, [self.device])
        self.assertEqual(receipt["count"], 158)
        self.assertEqual(receipt["registry"], "123456789")
        self.assertEqual(receipt["peak_ms"], 4.984)

    def test_invalid_commands(self):
        for text in [
            self.log.replace("submitted=79", "submitted=80"),
            self.log.replace("rt=1", "rt=0"),
            self.log.replace("4.984", "100.00"),
            self.log.replace("M5 Max", "M4 Pro"),
            self.log + "NB_REVIEW_LIMIT",
            self.log + "NB_OIDN_LIMIT 123",
            self.log * 2,
            self.log.replace(" registry=123456789", ""),
        ]:
            with self.subTest(log=text), self.assertRaises(ValueError):
                projects.guard(text, 1, [self.device])
        with self.assertRaises(ValueError):
            projects.guard(self.log + self.log.replace("123456789", "1111"), 2, [self.device])

    def test_monitor_release(self):
        queue = projects.CheckedQueue.__new__(projects.CheckedQueue)
        queue.out = projects.ROOT
        ticket = SimpleNamespace(memory=None)

        @contextmanager
        def take(_):
            yield ticket

        queue.queue = SimpleNamespace(take=take)
        proc = Mock()
        with patch.object(projects.shutil, "disk_usage", return_value=SimpleNamespace(free=projects.FLOOR-1)):
            with self.assertRaisesRegex(ValueError, "4 GB"):
                with queue.take("fixture") as claimed:
                    claimed.memory.wait(proc, .75)
        proc.wait.assert_not_called()
        self.assertIsNone(ticket.memory)

    def test_active_sampling(self):
        self.assertEqual(len(projects.SCENES), 8)
        for name in projects.SCENES:
            self.assertEqual(projects.TARGETS[name]["seeds"], [17431])
        policy = dict(samples=projects.CAP, use_adaptive_sampling=True, adaptive_threshold=.01)
        _, _, first, _ = camera_parameters(policy, projects.CAP)
        self.assertLess(first, projects.CAP)
        self.assertEqual(first, 80)

    def test_archived_junk_only(self):
        self.assertIsNone(projects.expanded(projects.ROOT, projects.SCENES["junk-shop"]))


if __name__ == "__main__":
    unittest.main()
