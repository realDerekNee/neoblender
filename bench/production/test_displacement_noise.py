"""Blender 5.2 fields measured with Position -> Noise -> Store Named Attribute."""

import unittest

import numpy as np
from displacement_noise import fbm


class NoiseFactor(unittest.TestCase):
    def test_blender_factors(self):
        points = np.array(
            [[-0.33, 0.125, 0.45], [0.47, 0.592, 0.519], [0, 0, 0], [7.304, 1.2, -0.2], [0.1, 0.2, 0.3]],
            np.float32,
        )
        p4 = np.column_stack((points, np.full(len(points), 0.375)))
        for p, detail, expected in [
            (points, 0, [0.39586729, 0.30080301, 0.5, 0.49142694, 0.56137502]),
            (points, 4, [0.39389533, 0.33417374, 0.5, 0.49454036, 0.54911572]),
            (points, 1.5, [0.39025748, 0.33034864, 0.5, 0.49363470, 0.55032086]),
            (p4, 0, [0.70963961, 0.59987855, 0.44282725, 0.65658677, 0.36795074]),
            (p4, 4, [0.69031942, 0.56922734, 0.47105789, 0.61450052, 0.39617220]),
            (p4, 1.5, [0.69229603, 0.57119328, 0.47208604, 0.61478770, 0.39536285]),
        ]:
            with self.subTest(dimension=p.shape[1], detail=detail):
                values = fbm(np.vstack((p, p[-1])) * 5, detail, 0.2, 2.0, True)
                np.testing.assert_allclose(values[:, 0], expected + expected[-1:], rtol=0, atol=2e-7)

    def test_batch_seam_and_negative_cells(self):
        points = np.tile([[-0.41, -1.25, 0.603, -0.77]], (131073, 1))
        points[-2, 3] = 0.08
        x = fbm(points, 2, 0.5, 2, False)
        self.assertEqual(x[0, 0], x[-1, 0])
        self.assertNotEqual(x[0, 0], x[-2, 0])
