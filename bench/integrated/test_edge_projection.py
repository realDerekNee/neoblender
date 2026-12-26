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

    def test_two_points_or_ninety_percent_per_pair(self):
        ref = np.zeros((2, 2, 3), np.uint8)
        ref[1, :, 2] = 100
        for cycles, value, passed in [(72, 70, True), (72, 69, False),
                                      (0, 0, True), (100, 89, False),
                                      (120, 90, True), (120, 89, False)]:
            with self.subTest(cycles=cycles, value=value):
                test = ref.copy()
                test[1, :, 2] = value
                cy = ref.copy()
                cy[1, :, 2] = cycles
                got = edge_check(test, cy, ref)
                self.assertEqual(got["cycles_gain"], cycles / 100)
                self.assertEqual(got["sharp"], passed)
                self.assertEqual(got["ref_energy"], 20000)

    def test_reject_flat_or_invalid(self):
        img = np.zeros((5, 5, 3), np.uint8)
        for ref in (img, img[:, :-1], img.astype(float)):
            with self.assertRaises(ValueError):
                edge_check(img, img, ref)
