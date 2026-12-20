"""CPU-only checks for the R6 reporting and serial admission path."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import run
from glass_six import idle_filter
from round_six import criteria, passing, widths


class RoundSix(unittest.TestCase):
    def test_eligibility_uses_cycles_and_does_not_round_deltas(self):
        target = dict.fromkeys(criteria, 1.0)
        q = {**target, "ssim": 1.00002}
        self.assertEqual(passing(q, [target]), [target])
        for k in criteria:
            self.assertFalse(passing({**q, k: 1. - 1.e-12}, [target]))

    def test_crop_keeps_all_positions(self):
        y, x = np.ogrid[:1080, :1920]
        c = np.exp(-((y - 876 - .47 * (x - 1134)) / 19.) ** 2)
        scene = np.repeat(c[:, :, None], 3, axis=2)
        full = widths(scene)
        small = widths(scene[675:, :1320], 675)
        self.assertEqual(full, small)
        self.assertEqual(len([x for x, _ in small if x >= 1249]), 18)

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
