"""Split-half estimates must retain both real offsets and signed noise residuals."""

import unittest

import numpy as np
from decompose import block_mean, decompose


class SplitTests(unittest.TestCase):
    def test_independent_errors(self):
        # Four mutually orthogonal, zero-mean perturbations, variance 4 each.
        u, v, w, z = [(2 * ((np.arange(16) >> k) % 2) - 1) * 2 for k in range(4)]
        a, b, x, y = 50 + u, 50 + v, 40 + w, 40 + z
        for args in [(a, b, x, y), (b, a, x, y), (x, y, a, b)]:
            r = decompose(*(i.astype(np.uint8) for i in args))
            self.assertEqual(r["total_mse"], 104)
            self.assertEqual(r["signal_mse"], 100)
            self.assertEqual(r["cycles_noise"], 2)
            self.assertEqual(r["neo_noise"], 2)
        self.assertEqual(decompose(u, v, w, z)["signal_mse"], 0)

    def test_no_clipping(self):
        v = np.array([0, 1])
        r = decompose(v, 1 - v, v, 1 - v)
        self.assertLess(r["signal_mse"], 0)
        self.assertIsNone(r["signal_fraction"])

    def test_reject_duplicate_half_and_invalid_input(self):
        a = np.arange(16, dtype=float)
        for args in [(a, a, -a, a), (a, -a, a, a), (a, -a, a, a[1:]), (a, -a, a, np.full_like(a, np.inf))]:
            with self.assertRaises(ValueError):
                decompose(*args)

    def test_block_size(self):
        x = np.arange(25).reshape(5, 5, 1)
        np.testing.assert_equal(block_mean(x, 2)[:, :, 0], [[3, 5], [13, 15]])
