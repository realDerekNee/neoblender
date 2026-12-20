import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from chart_stream import MAX_EARLY_PAGES, publish_prediction, read_plan


class TestPrediction(unittest.TestCase):
    def test_rejects_stale_or_oversized_predictions(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            for start, count in [(100, 1), (101, MAX_EARLY_PAGES+1)]:
                (p/"plan.ready").write_text(json.dumps(dict(start=start, pages=[{}]*count)))
                with self.assertRaises(ValueError):
                    read_plan(p, 101)

    def test_success_needs_matching_evaluated_inputs(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            guess = dict(page=0, rows=[["wood", "mix", 1, "Color"]])
            (p/"plan.ready").write_text(json.dumps(dict(start=77, pages=[guess])))
            item, = read_plan(p, 77)["pages"]
            src = p/"predicted0.tga"
            src.write_bytes(b"old")
            self.assertFalse(publish_prediction(p, item, dict(item, bump=["wood"])))
            self.assertFalse((p/"mip0.tga").exists())
            self.assertFalse(src.exists())
            src.write_bytes(b"new")
            self.assertTrue(publish_prediction(p, item, guess))
            self.assertEqual((p/"mip0.tga").read_bytes(), b"new")
