"""Run with Python unittest. All faults are synthetic, no scene inputs or GPU."""

import unittest
from unittest.mock import patch
import numpy as np
import guard


def survey():
    return {
        "valid": True,
        "result": dict(motion=False, unsupported=False, frames=[{"blocked": []} for _ in range(240)]),
    }


class Gate(unittest.TestCase):
    def test_all_frames(self):
        s = survey()
        self.assertFalse(guard.veto(s, 0))
        s["result"]["frames"][19]["blocked"].append("uncovered_border")
        self.assertEqual(guard.veto(s, 0), ["uncovered_border"])
        self.assertFalse(guard.veto(s, 20))
        s["result"]["motion"] = True
        self.assertIn("moving_receiver", guard.veto(s, 20))
        self.assertIn("no_coverage", guard.veto({"valid": False}, 0))

    def test_border_and_patch(self):
        y = np.full((1080, 1920, 3), 120, "u1")
        guide = y[::8, ::8].copy()
        self.assertLess(guard.inspect(y, guide)["patch"], 1.0)
        y[:, -1, :] = 0
        self.assertGreater(guard.inspect(y, guide)["line"], 0.03)
        y[-60:, :50, :] = 224
        self.assertGreater(guard.inspect(y, guide)["patch"], 32)

    def test_gate_local(self):
        target = np.full((1080, 1920, 3), 128, "u1")
        a = target.copy()
        a[200:240, 1200:1240, :] = 135
        self.assertIn("local_error", guard.compare(a, target, target)[0])
        self.assertFalse(guard.compare(target, target, target)[0])

    @patch("guard.exact")
    def test_fail_closed(self, exact):
        data = {"survey": survey(), "groups": [dict(probe=True, route="stock")] * 2}
        row = {"stock": []}
        guard.guard(None, None, None, 40, row, data)
        self.assertEqual(row["veto"], ["circuit_breaker"])
        exact.assert_called_once_with(None, None, None, 40, 20, [])


if __name__ == "__main__":
    unittest.main()
