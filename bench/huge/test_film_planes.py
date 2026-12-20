"""Bitwise parity with the former interleaved film normalization."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from film_planes import open_film, unpack


class FilmPlanesTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "0.film"

    def test_non_divisible_rows_and_combined_only(self):
        rng = np.random.default_rng(9701)
        for h, w, samples, indices in [
            (1, 2, 3, [0]),
            (63, 32, 9, [0, 1, 2]),
            (121, 19, 16, [0]),
            (62, 4097, 13, [2, 0, 1]),
        ]:
            with self.subTest(height=h):
                raw = rng.normal(size=(h, w, 3, 4)).astype("<f4")
                raw[0, 0, 0] = [0.0, -0.0, 1.0, 0.125]
                raw.tofile(self.path)
                with open_film(self.path, w, h) as film:
                    planes = unpack(film, w, h, samples, indices)
                self.assertEqual(set(indices), set(planes))
                raw /= samples
                for j in indices:
                    self.assertTrue(planes[j].flags.c_contiguous)
                    np.testing.assert_array_equal(
                        planes[j].view("u4"), raw[::-1, :, j].view("u4")
                    )

    def test_empty_bad_spp_nonfinite_and_wrong_size(self):
        raw = np.zeros((8, 2, 3, 4), "<f4")
        for spp, unused in [(1, 0), (0, 1), (1, np.inf), (1, np.nan)]:
            raw[:, :, 0, :3] = int(unused != 0)
            raw[2, 0, 2, 1] = unused
            raw.tofile(self.path)
            with open_film(self.path, 2, 8) as buf, self.assertRaises(ValueError):
                unpack(buf, 2, 8, spp, [0])
        for h in (7, 9):
            with self.assertRaises(ValueError):
                open_film(self.path, 2, h)
