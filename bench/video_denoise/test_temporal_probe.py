"""Offline checks for the motion diagnostic."""
import unittest

import numpy as np

from temporal_probe import triplet


class DisplayProbe(unittest.TestCase):
    def test_linear_ramp_and_endpoint_holds_are_invariant(self):
        a, b, c = [np.full((4, 3, 3), x, dtype='f') for x in [4, 12, 20]]
        for left, right in [(None, a), (a, None), (b, c), (a, b), (a, c)]:
            np.testing.assert_array_equal(triplet(left, b, right), b)

    def test_real_brief_flash_can_also_be_attenuated(self):
        dark = np.full((4, 3, 3), 72, dtype='f')
        flash = dark + 12
        out = triplet(dark, flash, dark)
        self.assertTrue(np.all(out > dark))
        self.assertTrue(np.all(out < flash))
        np.testing.assert_array_equal(triplet(dark, dark + 175, dark), dark + 175)


if __name__ == '__main__':
    unittest.main()
