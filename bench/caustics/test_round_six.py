"""CPU-only checks for the R6 reporting and serial admission path."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import run
from glass_six import idle_filter
from round_six import criteria, passing, qualified_ms, widths


class RoundSix(unittest.TestCase):
    def test_eligibility_uses_cycles_and_does_not_round_deltas(self):
        target = dict.fromkeys(criteria, 1.0)
        q = {**target, "ssim": 1.00002}
        self.assertEqual(passing(q, [target]), [target])
        for k in criteria:
            self.assertFalse(passing({**q, k: 1. - 1.e-12}, [target]))

    def test_faster_expensive_tier_cannot_be_ignored(self):
        c = dict.fromkeys(criteria, 1.)
        target = dict(c, first_ms=75.)
        better = dict(c, receiver=2., first_ms=71.)
        cheaper = dict(c, subject=.99, first_ms=18.)
        self.assertEqual(qualified_ms(target, [target, better, cheaper]), 71.)

    def test_crop_keeps_all_positions(self):
        y, x = np.ogrid[:1080, :1920]
        c = np.exp(-((y - 876 - .47 * (x - 1134)) / 19.) ** 2)
        scene = np.repeat(c[:, :, None], 3, axis=2)
        full = widths(scene)
        small = widths(scene[675:, :1320], 675)
        self.assertEqual(full, small)
        self.assertEqual(len([x for x, _ in small if x >= 1249]), 18)

    def test_sleep_tick_retries_under_original_deadline(self):
        now = [0]
        events = []

        @contextlib.contextmanager
        def ticket(cmd):
            events.append("in")
            yield
            events.append("out")

        def tick(args, *, serial):
            self.assertTrue(serial)
            self.assertFalse(run._worker.idle_tick)
            now[0] += 120
            run._worker.idle_tick = True
            return 75

        with (
            patch.object(run.quiet, "gpu_lock", ticket),
            patch.object(run.quiet, "main", tick),
            patch.object(run.time, "monotonic", lambda: now[0]),
            patch.object(run, "_worker", run.GpuRounds()),
        ):
            for _ in range(3):
                self.assertEqual(run._worker.render(["gpu_bench", "1920"]), 75)
            run._worker.release()
        self.assertEqual(events, ["in", "out", "in", "out"])

    def test_activity_in_queue_and_in_timing_are_different(self):
        state = {"1": ("started", "S", 11)}
        def contenders(*args):
            return [(k, "Blender") for k in state]
        with (
            patch.object(run.quiet, "competing", contenders),
            patch("glass_six.time.sleep"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            idle_filter(state.get),
        ):
            state["1"] = ("started", "S", 12)
            self.assertFalse(run.quiet.competing())
            self.assertFalse(run.quiet.competing(object(), {}))
            state["1"] = ("started", "S", 13)
            self.assertEqual(run.quiet.competing(object(), {}), [("1", "Blender")])
            state["1"] = ("reused pid", "S", 13)
            state["2"] = None
            self.assertEqual(len(run.quiet.competing()), 2)
