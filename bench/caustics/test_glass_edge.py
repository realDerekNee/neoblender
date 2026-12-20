"""Coverage and coordinate regressions for disjoint Cycles camera borders."""

import unittest

import numpy as np
from glass_edge import contrast_projection, profile_samples


class PartialFilm(unittest.TestCase):
    def test_cropped_profiles_coincide_exactly(self):
        y, x = np.ogrid[:1080, :1920]
        a = np.exp(-(((y - 877 - 0.47 * (x - 1135)) / 27.0) ** 2))
        frames = a[None, :, :]
        rows, profiles = profile_samples(frames, ["ref"], False, 3)
        self.assertEqual(len(rows), 142)
        for offset, count in ((675, 71), (810, 9), (945, 0)):
            with self.subTest(offset=offset):
                part, samples = profile_samples(frames[:, offset:], ["ref"], False, 3, first_row=offset)
                self.assertEqual(len(samples), count)
                expected = [r for r in rows if r["x"] in samples]
                self.assertEqual(part, expected)
                for x, v in samples.items():
                    np.testing.assert_array_equal(v, profiles[x])

    def test_contrast_uses_the_common_support_without_padding(self):
        template = np.random.default_rng(42).random((360, 640))
        frames = np.stack((template, template * 0.87)).repeat(3, 1).repeat(3, 2)
        for offset, height in ((0, 80), (675, 80), (810, 79)):
            with self.subTest(offset=offset):
                ratios, n = contrast_projection(frames[:, offset:], template, first_row=offset)
                self.assertEqual(n, height)
                np.testing.assert_allclose(ratios, [1.0, 0.87])
