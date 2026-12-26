"""Offline regression cases for the Studio score table. No hardware or queue."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import report


class ScoreRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.out = self.root / "review"

    def test_unmeasured_does_not_imply_unsupported(self):
        report.make(self.root)
        page = (self.out / "index.html").read_text()
        self.assertNotIn("该接口不支持", page)
        self.assertEqual(page.count("无本轮成片"), 33)
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 33)
        self.assertEqual({r["状态"] for r in rows}, {"未测"})
        self.assertTrue(all(not r["热帧中位 ms"] for r in rows))

    def test_incomplete_keeps_verified_arms_only(self):
        src = self.work / "spring"
        src.mkdir()
        arm = dict(first_ms=246, raw_ms=[246, 150, 240], warm_ms=195, process_ms=733,
                   status="measured", controls=dict(devices=["Real GPU"], actual_mean_spp=None,
                   missing_inputs=["/private/studio/input"], sampling=dict(threshold=.01)))
        row = dict(order=["cycles", "candidate"], seed=11, arms=dict(cycles=arm, candidate=dict(status="incomplete")))
        (src / "summary.json").write_text(json.dumps(dict(cap=96, main=dict(status="blocked"), rounds=[row])))
        (self.root / "review.json").write_text(json.dumps(dict(spring=dict(state="中止", notes="A < B"))))
        report.make(self.root)
        page = (self.out / "index.html").read_text()
        self.assertIn("A &lt; B", page)
        self.assertEqual(page.count("该接口不支持"), 1)
        raw = (self.out / "data.json").read_text()
        self.assertNotIn("/private", raw)
        scene = json.loads(raw)[0]
        self.assertEqual(scene["times"], dict(cycles=195, main=None, candidate=None))
        self.assertEqual(scene["rows"][0]["values"]["cycles"]["controls"]["sampling"]["threshold"], .01)


if __name__ == "__main__":
    unittest.main()
