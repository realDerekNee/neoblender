import unittest

import numpy as np

from shoulder import SHAPE, control, measure


class ShoulderTests(unittest.TestCase):
    def test_true_shadow_and_displaced_streak(self):
        ref = np.zeros(SHAPE, np.uint8) + 95
        ref[:, 63:] -= 15
        self.assertEqual(measure(ref, ref)['dip_error'], 0)
        damaged = ref.copy()
        damaged[210:240, 63] -= 21
        self.assertEqual(measure(damaged, ref)['dip_error'], 21)
        shifted = ref.copy()
        shifted[210:240, 67] -= 21
        result = measure(shifted, ref)
        self.assertEqual(result['dip_error'], 0)
        self.assertEqual(result['largest_nearby_error'], 21)

    def test_reject_unmatched_control(self):
        native = np.zeros(SHAPE, np.uint8)
        other = native.copy()
        other[1, 1, 1] = 1
        self.assertEqual(control(native, other), 1)
        with self.assertRaises(ValueError):
            control(native, other + 1)
        with self.assertRaises(ValueError):
            control(native, other[1:])
