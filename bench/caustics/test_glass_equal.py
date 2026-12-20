"""Regression cases for reporting timed comparisons, with no GPU dependencies."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from glass import stitch
from glass_board import highest
from glass_equal import comparison, fixed_film
from PIL import Image


def frame(role="cycles", cap=8192, ms=1000, **changes):
    return {
        "scene": "gate",
        "w": 640,
        "role": role,
        "tag": "test",
        "cap": cap,
        "first_ms": ms,
        "psnr": 42.1,
        "ssim": 0.98,
        "edge": 32.0,
        "subject": 40.0,
        "receiver": 38.0,
        **changes,
    }


class Qualification(unittest.TestCase):
    def test_better_global_score_does_not_buy_a_local_miss(self):
        (result,) = comparison([frame(), frame("registered", 3072, 50, psnr=45.0, receiver=37.99999)])
        self.assertEqual(result["time_only"], 20)
        self.assertEqual(result["ratio_if_qualified"], "")
        self.assertEqual(result["misses"], "receiver")

    def test_no_lower_target_substitution(self):
        original, lower = comparison(
            [frame(), frame(cap=1536, ms=400, edge=30.0), frame("followup", 3072, 60, edge=31.0)]
        )
        self.assertEqual(original["ratio_if_qualified"], "")
        self.assertEqual(lower["cycles_cap"], 1536)
        self.assertEqual(lower["ratio_if_qualified"], 6.667)

    def test_fastest_measured_passing_frame(self):
        result = list(
            comparison(
                [
                    frame(),
                    frame(cap=6144, ms=820, ssim=0.981),
                    frame(cap=3072, ms=500, ssim=0.9799999),
                    frame("registered", 3072, 100),
                    frame("shared", 8192, 300),
                    frame("original-registered", 3072, 12),
                ]
            )
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["ratio_if_qualified"], 8.2)
        self.assertEqual(result[1]["misses"], "ssim")

    def test_unverified_film_is_never_a_reference(self):
        with TemporaryDirectory(dir=".") as folder:
            path = Path(folder)
            (path / "full.png").touch()
            self.assertIsNone(fixed_film(path))
            (path / "ref.png").touch()
            (path / "combine.json").touch()
            self.assertEqual(fixed_film(path).name, "ref.png")
            (path / "full.json").touch()
            self.assertEqual(fixed_film(path).name, "ref.png")

    def test_full_sample_borders_use_top_down_pixel_order(self):
        with TemporaryDirectory(dir=".") as folder:
            cy = Path(folder) / "water/cycles"
            cy.mkdir(parents=True)
            for i in range(8):
                img = Image.new("RGB", (128, 9), (i, 20, 30))
                img.save(cy / f"band{i}.png")
                meta = {
                    "scene": "water",
                    "w": 128,
                    "h": 72,
                    "stage": f"band{i}",
                    "y0": 9 * (7 - i),
                    "y1": 9 * (8 - i),
                    "seed": 117,
                    "count": 8192,
                    "spp": 8192,
                    "offset": 0,
                    "device": "metal",
                    "threshold": 0,
                    "denoise": False,
                    "clamp": 0,
                    "glossy": 0,
                    "look": "None",
                    "exposure": 0,
                    "version": "test",
                }
                (cy / f"band{i}.json").write_text(json.dumps(meta))
            meta["y0"] = 1
            (cy / "band7.json").write_text(json.dumps(meta))
            with self.assertRaises(AssertionError):
                stitch(cy, 128)
            self.assertIsNone(fixed_film(cy))
            meta["y0"] = 0
            (cy / "band7.json").write_text(json.dumps(meta))
            stitch(cy, 128)
            with Image.open(fixed_film(cy)) as joined:
                self.assertEqual(joined.size, (128, 72))
                self.assertEqual(
                    [joined.getpixel((15, y))[0] for y in range(72)], [7 - y // 9 for y in range(72)]
                )
            self.assertNotIn("ms", json.loads((cy / "combine.json").read_text()))

    def test_invalid_scores_and_times_are_rejected(self):
        for r in [frame(ssim=float("nan")), frame(ms=-1), frame(ms=float("inf"))]:
            with self.assertRaises(ValueError):
                list(comparison([r, frame("registered")]))

    def test_summary_ignores_misses_and_does_not_maximize_ratio(self):
        high = {"cycles_cap": "8192", "ratio_if_qualified": ""}
        mid = {"cycles_cap": "6144", "ratio_if_qualified": "4.9"}
        low = {"cycles_cap": "3072", "ratio_if_qualified": "6.2"}
        self.assertIsNone(highest([high]))
        self.assertEqual(highest([low, high, mid]), mid)

    def test_no_comparison_without_an_independent_frame(self):
        self.assertFalse(list(comparison([frame("registered"), frame("shared")])))


if __name__ == "__main__":
    unittest.main()
