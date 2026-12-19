"""CPU checks. Run with python -m unittest discover -s bench/huge."""

import unittest

import numpy as np
from run import build_time
from score import compare, passed, quality, resources


class GateTests(unittest.TestCase):
    def test_detail_cannot_be_traded_for_psnr(self):
        threshold = np.array([31, 0.9, 25])
        self.assertFalse(passed(np.array([35, 0.99, 24.99]), threshold))
        self.assertFalse(passed(np.array([np.nan, 1, 26]), threshold))
        self.assertTrue(passed(threshold, threshold))

    def test_constant_shift_fails_even_if_native_reference_shares_it(self):
        x = np.ones((21, 21, 3), dtype=np.float64) * 0.4
        native = x + 0.1
        scores = compare(native, x + 0.01, native, x)
        self.assertTrue(scores["own_pass"])
        self.assertFalse(scores["common_pass"])
        with self.assertRaises(ValueError):
            quality(x, x[:10])

    def test_simultaneous_builds_and_gaps(self):
        durations = build_time([[9, 12], [1, 5], [2, 3], [4, 7]])
        self.assertEqual(durations, {"bvh_ms": 9000, "window_ms": 11000})
        for bad in [[], [[0, 1]], [[1, 1]], [[4, 2]], [[1, float("inf")]]]:
            with self.assertRaises(ValueError):
                build_time(bad)

    def test_worst_memory_and_median_build(self):
        def row(m, b):
            return {"footprint": m, "metal": m, "bvh_ms": b}

        native = [row(4, 2), row(6, 4), row(5, 28)]
        other = [row(7, 7), row(9, 5), row(8, 6)]
        r = resources(native, other, 10)
        self.assertEqual((r["metal"], r["c_metal"]), (6, 7))
        self.assertEqual((r["build_ms"], r["c_build_ms"]), (4, 6))
        self.assertTrue(r["resources"])
        self.assertFalse(resources(native, other, 5)["resources"])
        self.assertFalse(resources(other, native, 10)["resources"])
