"""CPU-only checks for the display-space comparison, no Blender required."""

import unittest

import numpy as np
from PIL import Image
from score import quality


class ReferenceTests(unittest.TestCase):
    def test_same_blank_is_not_fidelity(self):
        a = Image.new("RGB", (32, 32), "white")
        b = Image.new("RGB", (32, 32), "black")
        self.assertGreater(quality(a, a)[1], 0.9999)
        self.assertLess(quality(a, b)[1], 0.001)

    def test_detail_region(self):
        a = np.zeros((32, 32, 3), np.uint8)
        a[10:20:2, 10:20] = 255
        b = a.copy()
        b[10:20:2, 10:20] = 180
        score = quality(Image.fromarray(b), Image.fromarray(a))
        self.assertLess(score[2], score[0])
        self.assertLess(score[1], 1.0)

    def test_no_resize(self):
        with self.assertRaises(ValueError):
            quality(Image.new("RGB", (32, 32)), Image.new("RGB", (32, 31)))


if __name__ == "__main__":
    unittest.main()
