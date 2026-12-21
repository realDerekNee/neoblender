import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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
            self.assertTrue(gate.compare(*self.args, cy, cy, ref)["passed"])
            with Image.open(sheet) as board:
                self.assertEqual(board.getpixel((0, 26)), (0, 0, 1))
            clean.crop(first[1]).save(neo)
            with self.assertRaises(ValueError):
                gate.compare(*self.args, neo, cy, ref)
