"""Regression controls for highlight creation and disappearance."""
import unittest

import numpy as np

from lens_truth import measure, profiles


class NativeReflection(unittest.TestCase):
    def test_broad_light_alone_does_not_confirm_a_ridge(self):
        rows, contrast, offsets = profiles(np.full((72, 20), .25))
        self.assertTrue((rows > 0).all())
        self.assertTrue((contrast == 0).all())
        self.assertTrue(np.isnan(offsets).all())

    def test_a_gap_survives_the_measurement(self):
        window = np.full((72, 20), .25)
        window[:, 11] += .3
        window[36, 11] = .25
        _, contrast, offsets = profiles(window)
        self.assertEqual(np.flatnonzero(contrast <= 0).tolist(), [30])
        np.testing.assert_allclose(offsets[contrast > 0], 1)

    def test_distinct_seeds_and_causal_control(self):
        off = np.zeros((5, 3, 72, 20, 3), dtype=np.float32)
        off[..., 10, :] = .1
        a = off.copy()
        a[..., 10, :] += .25
        with self.assertRaises(ValueError):
            measure(dict(a=a, b=a.copy(), off=off))
        b = a.copy()
        b[..., 10, :] += .01
        rows, summary = measure(dict(a=a, b=b, off=off))
        self.assertEqual(len(rows), 915)
        self.assertEqual(len(summary), 15)
        self.assertEqual(sum(row['above_flanks_both'] for row in summary), 915)
        self.assertEqual(sum(row['central_above'] for row in summary), 375)
        self.assertAlmostEqual(rows[0]['center'], .255 / 3)
        self.assertEqual((rows[6 * 61 + 30]['x'], rows[6 * 61 + 30]['y']), (1331, 237))
        b[0, 0, 36] = np.nan
        with self.assertRaises(ValueError):
            measure(dict(a=a, b=b, off=off))


if __name__ == '__main__':
    unittest.main()
