"""Bitwise parity with the former interleaved film normalization."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import film_planes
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

    @unittest.skipUnless(
        film_planes._native, "build with sh bench/huge/build_planes.sh"
    )
    def test_native_and_portable_paths_share_hdr_and_error_handling(self):
        raw = (
            np.random.default_rng(1903).uniform(-20, 800, (77, 191, 3, 4)).astype("<f4")
        )
        raw[0, 1, 1] = [0, -0.0, 1234, -100]
        for n in (8, 12):
            fast = unpack(raw, 191, 77, n, [2, 1, 0])
            with patch.object(film_planes, "_native", None):
                portable = unpack(raw, 191, 77, n, [0, 1, 2])
            for idx in fast:
                np.testing.assert_array_equal(
                    fast[idx].view("u4"), portable[idx].view("u4")
                )
        raw[-1, -1, 1, 3] = -np.inf
        for loader in (film_planes._native, None):
            with (
                patch.object(film_planes, "_native", loader),
                self.assertRaises(ValueError),
            ):
                unpack(raw, 191, 77, 12, [0])

    def test_every_nonempty_subset(self):
        raw = np.random.default_rng(613).random((13, 7, 3, 4), dtype=np.float32)
        for loader in (film_planes._native, None):
            with patch.object(film_planes, "_native", loader):
                for bits in range(1, 8):
                    indices = {i for i in range(3) if bits & (1 << i)}
                    result = unpack(raw, 7, 13, 12, iter(indices))
                    self.assertEqual(set(result), indices)
                    for i in indices:
                        np.testing.assert_array_equal(result[i], raw[::-1, :, i] / 12)
                for invalid in ([], [-1], [0, 3]):
                    with self.assertRaises(ValueError):
                        unpack(raw, 7, 13, 12, invalid)

    def test_camera_passes_all_combinations(self):
        raw = np.random.default_rng(819).random((9, 5, 4, 4), dtype=np.float32)
        raw[0, 1, 1, 3] = 1e10
        rev = raw[::-1]
        expected = [rev[:, :, j] / 12 for j in range(4)]
        for j in (1, 3):
            expected[j][:, :, 3] = 1
        for j, scale in [(3, 12), (1, 1), (0, 12)]:
            scalar = np.ones_like(expected[0])
            scalar[:, :, :3] = rev[:, :, j, 3:4] / scale
            expected.append(scalar)
        expected.insert(6, expected[0])
        for loader in (film_planes._native, None):
            with patch.object(film_planes, "_native", loader):
                for bits in range(1, 256):
                    indices = {i for i in range(8) if bits & (1 << i)}
                    planes = unpack(raw, 5, 9, 12, indices)
                    self.assertEqual(indices, planes.keys())
                    for i in indices:
                        np.testing.assert_array_equal(planes[i], expected[i])
                    if {0, 6} <= indices:
                        self.assertFalse(np.shares_memory(planes[0], planes[6]))
                bad = raw.copy()
                bad[0, 2, 3, 1] = np.inf
                with self.assertRaises(ValueError):
                    unpack(bad, 5, 9, 12, [0])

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
