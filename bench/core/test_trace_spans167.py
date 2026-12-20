"""Reject inconsistent register-sized work budgets and misleading repeat records."""

import unittest

import numpy as np
from trace_repeat167 import compare
from trace_spans167 import spans


def synthetic():
    ts = []
    for frame in range(3):
        for sample in range(2):
            for phase, tag in enumerate(("shade_rows", "visibility_rows")):
                ts.append(
                    [frame, sample, phase, 0, tag, 1000.0 if not frame else 2.0 + phase]
                )
                ts.append([frame, sample, phase, 1, "film", 1.0])
    return {
        "width": 2048,
        "height": 64,
        "sample_group": 4,
        "stages": 1,
        "spp": 8,
        "shared_filter": True,
        "direct_limit": 262144,
        "scattering": False,
        "ms": [4020, 15, 15],
        "trace_ms": [4004, 14, 14],
        "resolve_ms": [2002, 8, 8],
        "timestamps": ts,
    }


class Rows(unittest.TestCase):
    def test_hot_sums(self):
        stride, hot = spans(synthetic())
        self.assertEqual(stride, 32)
        np.testing.assert_array_equal(hot, [[4.0, 6.0], [2.0, 2.0]])

    def test_missing_and_duplicated_stripe(self):
        n = synthetic()
        n["timestamps"].pop()
        with self.assertRaises(AssertionError):
            spans(n)
        n = synthetic()
        n["timestamps"][8][3] = 128
        with self.assertRaises(AssertionError):
            spans(n)
        n = synthetic()
        n["timestamps"][0][4] = "visibility_rows"
        with self.assertRaises(AssertionError):
            spans(n)

    def test_cross_charging(self):
        n = synthetic()
        n["resolve_ms"][1] = 7
        with self.assertRaises(AssertionError):
            spans(n)
        n = synthetic()
        n["timestamps"][-1][-1] = -1.0
        n["trace_ms"][-1] -= 2
        n["resolve_ms"][-1] -= 2
        with self.assertRaises(AssertionError):
            spans(n)

    def test_sparse_repeat(self):
        a = np.ones((5, 7, 3), np.float32)
        b = a.copy()
        b[3, 6] = 0.5
        b[1, 2, 1] = 0.99999
        z = compare(a, b, a.shape)
        self.assertEqual(
            (z["nonzero_pixels"], z["pixels_over_1e_4"], z["rgb_x"], z["rgb_y"]),
            (2, 1, 6, 3),
        )
        same = compare(a, a, a.shape)
        self.assertEqual(
            (same["nonzero_pixels"], same["abs_max"], same["rgb_x"]), (0, 0, "")
        )


if __name__ == "__main__":
    unittest.main()
