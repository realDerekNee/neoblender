"""CPU-only checks for the display-space comparison, no Blender required."""

import unittest

import numpy as np
from PIL import Image
from score import quality, passes_gate, independent_mse, reference_noise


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

    def test_reference_noise(self):
        a = np.full((8, 8, 3), 14, dtype="uint8")
        b = np.full_like(a, 20)
        self.assertEqual(reference_noise(a, b), 9.0)
        self.assertEqual(reference_noise(b, a), 9.0)
        self.assertEqual(reference_noise(b, b), 0.0)
        with self.assertRaises(ValueError):
            reference_noise(a, b[1:])

    def test_gate(self):
        gate = np.array([33.0, 0.92, 26.0])
        self.assertTrue(passes_gate(gate, gate))
        self.assertFalse(passes_gate(np.array([34.0, 0.98, 25.9]), gate))
        self.assertFalse(passes_gate(np.array([34.0, 0.98, np.inf]), gate))

    def test_independent_error(self):
        trial = Image.new("RGB", (2, 1), (120, 120, 120))
        a = np.array([[[90] * 3, [110] * 3]], np.float32)
        b = np.full_like(a, 100)
        self.assertEqual(independent_mse(trial, a, b), 400)
        self.assertEqual(independent_mse(trial, b, a), 400)

    def test_no_resize(self):
        with self.assertRaises(ValueError):
            quality(Image.new("RGB", (32, 32)), Image.new("RGB", (32, 31)))


if __name__ == "__main__":
    unittest.main()
