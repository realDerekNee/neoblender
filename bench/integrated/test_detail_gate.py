import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import detail_gate as gate


class Details(unittest.TestCase):
    def setUp(self):
        self.plan = json.loads(gate.REGIONS.read_text())
        self.entry = next(iter(self.plan["scenes"].values()))
        self.args = (self.entry["source"], self.entry["res"], 17431)

    def test_fixed_coordinates(self):
        seen = set()
        for item in self.plan["scenes"].values():
            source = item["source"]
            self.assertNotIn(source, seen)
            seen.add(source)
            for seed in (17431, 7927):
                rects = gate.registered(source, item["res"], seed)
                self.assertEqual(len(rects), 4)
                for _, (x, y, right, bottom) in rects:
                    self.assertEqual((right - x, bottom - y), (256, 192))
        self.assertEqual(len(seen), 9)
        with self.assertRaises(ValueError):
            gate.registered(self.args[0], [100, 100], 7927)
        with self.assertRaises(ValueError):
            gate.registered(self.args[0], self.args[1], 233)
        self.assertIsNone(gate.registered("unknown", self.args[1], 17431))
        with patch.object(gate, "REGIONS", Path(__file__)), self.assertRaises(ValueError):
            gate.registered(*self.args)

    def test_one_bad_pixel_fails_even_when_other_boxes_improve(self):
        with tempfile.TemporaryDirectory() as folder:
            ref, cy, neo, sheet = [Path(folder) / f"{k}.png" for k in ("ref", "cy", "neo", "sheet")]
            clean = Image.new("RGB", tuple(self.args[1]))
            clean.save(ref)
            first, _, third, _ = gate.registered(*self.args)
            a, b = clean.copy(), clean.copy()
            a.putpixel(first[1][:2], (0, 0, 1))
            b.paste((255, 255, 255), third[1])
            a.save(neo)
            b.save(cy)
            result = gate.compare(*self.args, neo, cy, ref, sheet)
            self.assertFalse(result["passed"])
            self.assertEqual(result["boxes"][0]["neo_sse"], 1)
            self.assertEqual(result["boxes"][2]["cycles_sse"], 255**2 * 256 * 192 * 3)
            self.assertIsNone(result["boxes"][2]["sharpness_pass"])
            self.assertTrue(result["boxes"][2]["rmse_pass"])
            self.assertTrue(result["boxes"][2]["flat_exact"])
            self.assertTrue(result["boxes"][2]["passed"])
            self.assertFalse(result["boxes"][0]["flat_exact"])
            self.assertFalse(result["boxes"][0]["passed"])
            self.assertFalse(gate.compare(*self.args, cy, cy, ref)["passed"])
            with Image.open(sheet) as board:
                self.assertEqual(board.getpixel((0, 26)), (0, 0, 1))
            clean.crop(first[1]).save(neo)
            with self.assertRaises(ValueError):
                gate.compare(*self.args, neo, cy, ref)

    def test_projection_threshold_and_signed_gradients(self):
        # 3 channels, both axes, rising and falling edges, energy beyond int32.
        v = ((np.indices((192, 256)).sum(axis=0) % 2) * 200).astype(np.uint8)
        ref = np.repeat(v[:, :, None], 3, axis=2)
        cy = 200 - ref
        at = gate.sharpness(np.minimum(ref, 180), cy, ref)
        self.assertTrue(at["sharpness_pass"])
        self.assertGreater(at["reference_dot"], 2**31)
        self.assertEqual(at["neo_projection"], 0.9)
        self.assertEqual(at["cycles_projection"], -1.0)
        self.assertFalse(gate.sharpness(np.minimum(ref, 179), ref, ref)["sharpness_pass"])
        self.assertIsNone(gate.sharpness(ref, cy, ref * 0)["neo_projection"])

    def test_relative_floor_in_percentage_points_and_absolute_alternative(self):
        ref = np.array([[[0], [200]]], dtype=np.uint8)

        def edge(n, c):
            return gate.sharpness(np.minimum(ref, n), np.minimum(ref, c), ref)

        for n, c in ((88, 92), (178, 182), (180, 200)):
            self.assertTrue(edge(n, c)["sharpness_pass"])
            self.assertFalse(edge(n - 1, c)["sharpness_pass"])
        self.assertIsNone(gate.sharpness(ref, ref, ref * 0)["projection_threshold"])

    def test_rmse_win_cannot_hide_one_soft_box(self):
        with tempfile.TemporaryDirectory() as directory:
            ref, cy, neo = [Path(directory) / f"{k}.png" for k in ("ref", "cy", "neo")]
            image = Image.new("RGB", tuple(self.args[1]))
            boxes = gate.registered(*self.args)
            for _, (x, y, _, y1) in boxes:
                image.paste((60, 25, 75), (x, y, x + 128, y1))
            image.save(ref)
            image.save(neo)
            Image.eval(image, lambda v: v + 100).save(cy)
            self.assertTrue(gate.compare(*self.args, neo, cy, ref)["passed"])
            image.paste((0, 0, 0), boxes[-1][1])
            image.save(neo)
            result = gate.compare(*self.args, neo, cy, ref)
            self.assertFalse(result["passed"])
            self.assertEqual([b["passed"] for b in result["boxes"]], [True] * 3 + [False])
            self.assertTrue(all(b["rmse_pass"] for b in result["boxes"]))
            self.assertEqual(result["boxes"][-1]["neo_projection"], 0)
