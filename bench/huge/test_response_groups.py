import unittest
from itertools import permutations

import numpy as np
from response_groups import measure


class IndependentResponses(unittest.TestCase):
    def test_correlated_noise_drops_the_paired_diagonal(self):
        x = np.array([[1, -4], [2, 5], [6, 0], [-1, 2]], dtype=np.float32)
        y = np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.float32)
        off = np.zeros_like(x)
        m = measure((x, off), (y, off), range(4))

        def cross(a, b):
            return sum(float(a[i] @ b[j]) for i, j in permutations(range(4), 2)) / 12

        self.assertAlmostEqual(m["gain"], cross(x, y) / cross(y, y))
        self.assertAlmostEqual(m["signed_error"], cross(x - y, x - y))
        self.assertGreater(m["gain_jackknife_se"], 0)

    def test_gain_change_uses_a_shared_denominator(self):
        x = np.arange(1, 9, dtype=float).reshape(4, 2)
        z = x * 0
        m = measure((1.5 * x, z), (x, z), range(4), previous=(0.5 * x, z))
        self.assertAlmostEqual(m["gain"], 1.5)
        self.assertAlmostEqual(m["cross_pct"], 50)
        self.assertAlmostEqual(m["change_gain"], 1)
        self.assertAlmostEqual(m["change_gain_jackknife_se"], 0)

    def test_negative_cross_products_are_unresolved(self):
        z = np.zeros((2, 1))
        trial = (np.array([[0.0], [2.0]]), z)
        ref = (z + 1, z)
        m = measure(trial, ref, [5, 7])
        self.assertLess(m["signed_error"], 0)
        self.assertIsNone(m["cross_pct"])
        self.assertIsNone(m["rms_pct_of_image"])
        self.assertNotIn("gain_jackknife_se", m)
        weak = measure(ref, (np.array([[-1.0], [2.0]]), z), [5, 7])
        self.assertIsNone(weak["gain"])
        self.assertIsNone(weak["cross_pct"])

    def test_rejects_bad_pairs(self):
        x = np.ones((3, 2, 1))
        p = (x, x * 0)
        with self.assertRaises(ValueError):
            measure(p, p, [1, 2, 1])
        for q in [(x, x[:, 0]), (x * np.nan, x), (x[..., 0], x[..., 0])]:
            with self.assertRaises(ValueError):
                measure(q, p, range(3))
