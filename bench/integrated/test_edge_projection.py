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

    def test_absolute_escape_and_relative_boundary(self):
        ref = np.zeros((2, 2, 3), np.uint8)
        ref[1, :, 2] = 100
        for value, calibration, result in ((89,100,False), (90,100,True), (74,76,True), (73,76,False), (89,91,True)):
            test = ref.copy()
            test[1, :, 2] = value
            cycles = ref.copy()
            cycles[1, :, 2] = calibration
            got = edge_check(test, cycles, ref)
            self.assertEqual(got["cycles_gain"], calibration/100)
            self.assertEqual(got["sharp"], result)
            self.assertEqual(got["ref_energy"], 20000)

    def test_reject_flat_or_invalid(self):
        img = np.zeros((5, 5, 3), np.uint8)
        for ref in (img, img[:, :-1], img.astype(float)):
            with self.assertRaises(ValueError):
                edge_check(img, img, ref)
