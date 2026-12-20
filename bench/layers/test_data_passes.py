import unittest

import numpy as np

from data_passes import geometry


class DataPasses(unittest.TestCase):
    def test_coverage_excluded_from_distance_and_angle(self):
        ref = {"A.Depth": np.array([[[7], [1.e10], [4.]]]),
               "A.Normal": np.array([[[1., 0., 0.], [0., 0., 0.], [0., 2., 0.]]])}
        actual = {"A.Depth": np.array([[[8.], [1.], [1.e10]]]),
                  "A.Normal": np.array([[[.1, 0., 0.], [1., 0., 0.], [0., -1., 0.]]])}
        depth, normal = geometry(actual, ref)
        self.assertAlmostEqual(depth["z_mae"], 1.)
        self.assertAlmostEqual(depth["mismatch"], 2/3)
        self.assertAlmostEqual(normal["extra"], 1/3)
        self.assertAlmostEqual(normal["angle_degrees"], 90.)

    def test_swapping_ranks_preserves_coverage(self):
        k = "B.CryptoMaterial00"
        x = np.array([[[.01, .4, -.22, .6]]], dtype=np.float32)
        y = x[..., [2, 3, 0, 1]].copy()
        def delta():
            return next(geometry({k: y}, {k: x}))["matte_l1"]
        self.assertEqual(delta(), 0.)
        y[0, 0, 0] = 3.
        self.assertAlmostEqual(delta(), 1.2)
        with self.assertRaises(ValueError):
            list(geometry({}, {k: x}))
