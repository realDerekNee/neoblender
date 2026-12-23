"""The motion guard must be scoped to one job and must respect live Studio tickets."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import motion
import official
import run


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_queue_is_only_applied_to_motion_children(self):
        src = self.root / "input.blend"
        src.write_bytes(b"fixture")
        field = "CYCLES_CONCURRENT_STATES_MAX"
        growth = "CYCLES_CONCURRENT_STATES_GROW_PERCENT"

        def child(cmd, *_args, child_env, **kwargs):
            self.assertEqual(os.environ[field], "4194304")
            self.assertEqual(os.environ[growth], "5")
            self.assertEqual(child_env[field], "2097152")
            self.assertEqual(child_env[growth], "0")
            job = json.loads(cmd[-1])
            self.assertEqual(job["max_states"], 2097152)
            self.assertEqual(job["growth_percent"], 0)
            raise InterruptedError("captured")

        with (
            patch.dict(os.environ, {field: "4194304", growth: "5"}),
            patch.object(official, "ROOT", self.root),
            patch.object(official, "asset", return_value=src),
            patch.object(official, "scripts_allowed", return_value=False),
            patch.object(official, "guarded", side_effect=child),
            self.assertRaisesRegex(InterruptedError, "captured"),
        ):
            motion.cycles("qguard", [0, 1, 2, 3, 4], 32, 17431, states=2097152)

    def test_default_has_no_inherited_state_overrides(self):
        src = self.root / "input.blend"
        src.write_bytes(b"fixture")
        fields = {
            "CYCLES_CONCURRENT_STATES_MAX": "2097152",
            "CYCLES_CONCURRENT_STATES_GROW_PERCENT": "0",
        }

        def child(cmd, *_args, child_env, **kwargs):
            job = json.loads(cmd[-1])
            self.assertEqual(job["queue"], "default")
            self.assertNotIn("max_states", job)
            self.assertNotIn("growth_percent", job)
            self.assertTrue(kwargs["spring_cycles"])
            for k, v in fields.items():
                self.assertEqual(os.environ[k], v)
                self.assertNotIn(k, child_env)
            raise InterruptedError("captured")

        with (
            patch.dict(os.environ, fields),
            patch.object(official, "ROOT", self.root),
            patch.object(official, "asset", return_value=src),
            patch.object(official, "scripts_allowed", return_value=False),
            patch.object(official, "guarded", side_effect=child),
            self.assertRaisesRegex(InterruptedError, "captured"),
        ):
            motion.cycles("default", [0, 1], 32, 17431)

    def test_queue_parameters_are_checked_as_a_pair(self):
        from motion_score import queue_limits

        self.assertIsNone(queue_limits({}))
        for r in [
            {"max_states": 2097152},
            {"growth_percent": 0},
            {"max_states": 0, "growth_percent": 0},
        ]:
            with self.assertRaises(ValueError):
                queue_limits(r)
        args = {"max_states": 2097152, "growth_percent": 0}
        self.assertEqual(queue_limits(args), args)

    def test_wait_behind_an_earlier_ticket_and_preserve_other_files(self):
        import studio_queue

        lock = self.root / ".gpu-bench.lock"
        queue = self.root / ".gpu-queue"
        queue.mkdir()
        prev = queue / "00000000000000000001-123"
        prev.write_text(json.dumps({"pid": 123, "waiter": 123}))
        stray = queue / ".unfinished"
        stray.write_text("hidden")
        ready = False

        def advance(_):
            nonlocal ready
            self.assertTrue(prev.exists())
            ready = True

        with (
            patch.object(studio_queue, "alive", side_effect=lambda _pid: not ready),
            patch.object(studio_queue.time, "sleep", side_effect=advance),
            self.assertRaisesRegex(RuntimeError, "aborted"),
            studio_queue.turn(lock) as first,
        ):
            self.assertTrue(ready)
            self.assertTrue(first())
            self.assertEqual(len(list(queue.iterdir())), 3)
            ready = False
            self.assertFalse(first())
            raise RuntimeError("aborted")
        self.assertEqual(set(queue.iterdir()), {prev, stray})
        self.assertFalse(lock.exists())

    def test_paired_phases_do_not_queue_behind_themselves(self):
        lock = self.root / ".gpu-bench.lock"
        queue = self.root / ".gpu-queue"
        queue.mkdir()
        with (
            patch.object(run.quiet, "LOCK", lock),
            patch.object(run.quiet, "owns", return_value=False),
            patch.object(run.quiet, "prepared_pid") as prepare,
            self.assertRaisesRegex(RuntimeError, "lost shared frame"),
        ):
            run.guarded([], self.root, lease=object())
        prepare.assert_not_called()
        self.assertEqual(list(queue.iterdir()), [])
