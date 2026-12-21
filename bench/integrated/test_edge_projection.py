import unittest

import numpy as np
from edge_projection import edge_check


class EdgeProjection(unittest.TestCase):
    def test_signed_not_gradient_magnitude(self):
        ref = np.array([[[20] * 3, [220] * 3], [[20] * 3, [220] * 3]], np.uint8)
        for img, gain in [(ref, 1), (ref[:, ::-1], -1), (ref + 10, 1)]:
            got = edge_check(img, ref, ref)
            self.assertEqual(got["neo_gain"], gain)
            self.assertEqual(got["sharp"], gain >= 0.9)

    def test_threshold_independent_of_comparator(self):
        ref = np.zeros((2, 2, 3), np.uint8)
        ref[1, :, 2] = 100
        for value in (89, 90, 91):
            test = ref.copy()
            test[1, :, 2] = value
            got = edge_check(test, np.zeros_like(ref), ref)
            self.assertEqual(got["cycles_gain"], 0)
            self.assertEqual(got["sharp"], value >= 90)
            self.assertEqual(got["ref_energy"], 20000)

    def test_reject_flat_or_invalid(self):
        img = np.zeros((5, 5, 3), np.uint8)
        for ref in (img, img[:, :-1], img.astype(float)):
            with self.assertRaises(ValueError):
                edge_check(img, img, ref)
