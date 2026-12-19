"""Regression cases for asymmetric reference and false-energy passes."""

import unittest

import numpy as np
from gates import assess


class DualSeed(unittest.TestCase):
    def setUp(self):
        self.mid = np.ones((8, 8, 3))
        self.pattern = np.tile([0.125, -0.125], (8, 4))[:, :, None]
        self.a = self.mid + self.pattern
        self.b = self.mid - self.pattern

    def test_asymmetry(self):
        # Much closer to A than A is to B, but farther from B than A is.
        x = self.a + 0.32 * self.pattern
        f, r = assess(self.a, self.b, x), assess(self.b, self.a, x)
        self.assertAlmostEqual(f["ratio_42"], 0.16)
        self.assertAlmostEqual(f["ratio_83"], 1.16)
        self.assertTrue(f["energy_ok"])
        self.assertFalse(f["passed"])
        self.assertFalse(r["passed"])
        self.assertEqual(f["ratio"], r["ratio"])

    def test_threshold_inclusive(self):
        self.assertTrue(assess(self.a, self.b, self.a)["passed"])
        self.assertTrue(assess(self.a, self.b, self.b)["passed"])

    def test_same_color_shift_and_cancelled_channels(self):
        for x in [self.mid + 0.021, self.mid + [0.031, -0.031, 0]]:
            f = assess(self.a, self.b, x)
            self.assertTrue(f["both_seeds"])
            self.assertFalse(f["energy_ok"])
            self.assertFalse(f["passed"])

    def test_local_red_warning_is_separate(self):
        x = self.mid.copy()
        x[4:6, 4:6, 0] += 0.060574
        f = assess(self.a, self.b, x)
        self.assertTrue(f["passed"])
        self.assertFalse(f["local_diagnostic"])
        self.assertEqual((f["tile_x"], f["tile_y"], f["tile_channel"]), (2, 2, "R"))
        self.assertAlmostEqual(f["signed_tile_pct"], 6.0574)

    def test_odd_dimensions_include_last_pixel(self):
        x = self.mid[:7, :5].copy()
        x[-1, -1, 2] = 0.7
        f = assess(self.a[:7, :5], self.b[:7, :5], x)
        self.assertEqual((f["tile_x"], f["tile_y"], f["tile_channel"]), (3, 3, "B"))
        self.assertAlmostEqual(f["signed_tile_pct"], -30)

    def test_nonfinite_invalid(self):
        with self.assertRaises(ValueError):
            assess(self.a, self.b, self.mid * np.nan)
        self.assertFalse(assess(self.a * 0, self.a * 0, self.a * 0)["passed"])
