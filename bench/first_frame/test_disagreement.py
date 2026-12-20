import unittest
import numpy as np

from disagreement import measure


class SpatialError(unittest.TestCase):
    def test_independent_references_and_order(self):
        reference = np.full((4, 6, 3), 0., dtype=np.float64)
        a = reference.copy()
        b = reference.copy()
        a[0] += 1
        b[1] += 1
        x = reference.copy()
        x[2:, 3:] = [2, -2, 2]
        r = measure(x, a, b, reference, columns=2, rows=2)
        self.assertEqual(r["mse"], 1)
        self.assertEqual(r["excess"], 1)
        self.assertEqual(r["cells"][0]["box"], [3, 2, 6, 4])
        self.assertEqual(r["cells"][0]["bias"], [2., -2., 2.])
        self.assertEqual(measure(reference, a, b, reference, 2, 2)["mse"], 0)

    def test_different_sizes(self):
        a = np.zeros((16, 16, 3))
        with self.assertRaises(ValueError):
            measure(a[:-1], a, a, a)
