import unittest

import numpy as np
from window_gate import compare


class DetailGate(unittest.TestCase):
    def setUp(self):
        self.spec = {
            "width": 4,
            "height": 2,
            "windows": [["top", 0, 0, 4, 1], ["edge", 2, 1, 2, 1]],
        }
        self.ref = np.full((2, 4, 3), 255, np.uint8)
        self.ref[:, 0, 2] = 0
        self.ref[1, 2, 2] = 0
        self.neo = self.ref.copy()
        self.cycles = self.ref.copy()

    def test_rejects_one_window_despite_lower_global_error(self):
        self.neo[1, 3, 0] = 254
        self.cycles[0] = 255 - self.ref[0]
        rows = compare(self.spec, self.ref, self.neo, self.cycles)
        self.assertTrue(rows["top"]["passed"])
        self.assertEqual(rows["top"]["cycles_mae"], 255)
        self.assertFalse(rows["edge"]["passed"])
        self.assertEqual(rows["edge"]["neo_mae"], 1 / 6)

    def test_single_bright_error_can_fail_rmse_alone(self):
        self.neo[0, 1, 0] = 245
        self.cycles[0, :, :2] = 253
        row = compare(self.spec, self.ref, self.neo, self.cycles)["top"]
        self.assertLess(row["neo_mae"], row["cycles_mae"])
        self.assertGreater(row["neo_rmse"], row["cycles_rmse"])
        self.assertFalse(row["passed"])

    def test_flat_reference_accepts_only_an_exact_copy(self):
        self.ref.fill(128)
        self.neo.fill(128)
        rows = compare(self.spec, self.ref, self.neo, self.cycles)
        self.assertTrue(all(v["passed"] and v["flat_exact"] for v in rows.values()))
        self.neo[0, 1, 0] = 129
        top = compare(self.spec, self.ref, self.neo, self.cycles)["top"]
        self.assertIsNone(top["sharpness_pass"])
        self.assertFalse(top["passed"])

    def test_equal_absolute_errors_pass(self):
        self.ref.fill(127)
        self.neo.fill(0)
        self.cycles.fill(254)
        self.assertFalse(
            any(
                v["passed"]
                for v in compare(self.spec, self.ref, self.neo, self.cycles).values()
            )
        )
        for v in (self.neo, self.cycles, self.ref):
            v[:, 2, 1] += 1
        self.assertTrue(
            all(
                v["passed"]
                for v in compare(self.spec, self.ref, self.neo, self.cycles).values()
            )
        )

    def test_no_clipped_empty_or_duplicate_windows(self):
        box = self.spec["windows"][0]
        for windows in (
            [],
            [box, box],
            [["a", 0, 0, 0, 1]],
            [["a", -1, 0, 1, 1]],
            [["a", 3, 1, 2, 1]],
        ):
            with self.subTest(windows=windows), self.assertRaises(ValueError):
                compare(
                    dict(self.spec, windows=windows), self.ref, self.neo, self.cycles
                )

    def test_missing_or_non_display_pixels_fail(self):
        for frame in (
            self.neo[:, :-1],
            self.neo.astype(float),
            np.full_like(self.neo, np.nan, dtype=float),
        ):
            with self.assertRaises(ValueError):
                compare(self.spec, self.ref, frame, self.cycles)
