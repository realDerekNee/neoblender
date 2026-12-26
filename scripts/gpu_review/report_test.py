"""Offline regression cases for the Studio score table. No hardware or queue."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

import report


class ScoreRows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work = self.root / "work"
        self.work.mkdir()
        self.out = self.root / "review"

    def record(self, key, doc, **notes):
        src = self.work / key
        src.mkdir(exist_ok=True)
        (src / "summary.json").write_text(json.dumps(doc))
        (self.root / "review.json").write_text(json.dumps({key: notes}))
        return src

    @staticmethod
    def png(path, size=(1920, 1080)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size).save(path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def build(self, key):
        report.make(self.root)
        data = json.loads((self.out / "data.json").read_text())
        return next(s for s in data if s["scene"] == key)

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

    def test_partial_production_keeps_originals_in_the_requested_round(self):
        arms = dict(cycles=dict(status="measured", raw_ms=[8, 6, 4], first_ms=8, warm_ms=5,
                                process_ms=20, controls={}), main=dict(status="incomplete"))
        row = dict(seed=17431, order=list(report.ROLES), arms=arms)
        src = self.record("classroom", dict(scene="classroom", cap=96, status="stopped", rounds=[row, row]),
                          round=2)
        self.png(src / "round-1/candidate/frame.png")
        self.png(src / "round-2/cycles/worker.png")
        self.png(src / "round-2/main/first-AgX.png")
        scene = self.build("classroom")
        self.assertEqual(scene["times"], dict(cycles=5, main=None, candidate=None))
        self.assertEqual(scene["images"]["cycles"]["source"], "round-2/cycles/worker.png")
        self.assertNotIn("candidate", scene["images"])
        self.assertFalse(scene["images"]["main"]["verified"])
        page = (self.out / "index.html").read_text()
        for text in ("第 2 轮", "种子 17431", "原生 AgX 首帧，视图未对齐", "Standard · Cycles 原图"):
            self.assertIn(text, page)
        self.assertNotIn("classroom-candidate.png", page)

    def test_pre_display_product_keeps_only_native_images_of_this_seed(self):
        key = "phone_dark"
        src = self.record(key, dict(scene=key, status="incomplete", cap=256, rows=[]))
        sha = self.png(src / "365/main/phone_dark_256spp.png", (1280, 720))
        self.png(src / "2027/embedded-2027/phone_dark_256spp.png", (1280, 720))
        self.png(src / "365/embedded-365/phone_dark_128spp.png", (1280, 720))
        self.png(src / "reference/reference.png", (1280, 720))
        scene = self.build(key)
        self.assertEqual(scene["images"]["main"]["sha256"], sha)
        self.assertFalse(scene["images"]["main"]["verified"])
        self.assertEqual(scene["rows"][0]["seed"], 365)
        self.assertFalse(scene["rows"][0]["values"])
        self.assertFalse(scene["images"]["cycles"] or scene["images"]["candidate"])
        with (self.out / "scores.csv").open(encoding="utf-8-sig") as f:
            row, = (r for r in csv.DictReader(f) if r["场景"] == "Phone" and r["引擎"] == "main")
        self.assertEqual(row["状态"], "未完成，未计时")
        self.assertIn("原生 AgX 末帧", row["本页图像"])
        self.assertFalse(row["热帧中位 ms"])

    def test_bad_png_does_not_hide_a_verified_peer(self):
        key = "perfume_glass"
        row = dict(seed=365, order=list(report.ROLES), raw_ms={"cycles": [9, 4, 6]},
                   warm_ms={"cycles": 5}, process_ms={"cycles": 22, "display": 8},
                   linear={"cycles": {}}, receipts={"cycles": {}})
        src = self.work / key / "365"
        row["png_sha256"] = dict(cycles=self.png(src / "cycles.png", (1280, 720)), main="bad")
        self.png(src / "main.png", (1280, 720))
        self.png(src / "candidate.png", (1280, 719))
        self.record(key, dict(scene=key, cap=128, rows=[row], status="incomplete"))
        scene = self.build(key)
        self.assertEqual(scene["times"], dict(cycles=5, main=None, candidate=None))
        self.assertTrue(scene["images"]["cycles"]["verified"])
        self.assertIn("哈希不符", scene["images"]["main"]["problem"])
        self.assertIn("尺寸不符", scene["images"]["candidate"]["problem"])
        self.assertTrue((self.out / "perfume_glass-cycles.png").samefile(src / "cycles.png"))
        self.assertFalse((self.out / "perfume_glass-main.png").exists())

    def test_registration_and_selection_are_not_inferred_from_filenames(self):
        doc = dict(scene="spring", cap=96, status="stopped", rounds=[])
        for changes in ({"scene": "monster"}, {"cap": 32}, {"target": {"frame": 6}},
                        {"rounds": [dict(seed=1, order=["cycles"], arms={})]},
                        {"rounds": [dict(seed=17431, order=["cycles"],
                                         arms={"cycles": {"ticket": "spring-000-2-cycles"}})]}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.record("spring", {**doc, **changes})
                report.make(self.root)
        for notes in ({"path": "../other"}, {"seed": 999}, {"round": 0}, {"seed": 365, "round": 2}):
            with self.subTest(notes=notes), self.assertRaises(ValueError):
                self.record("spring", doc)
                self.record("phone_dark", dict(scene="phone_dark", cap=256, rows=[]), **notes)
                report.make(self.root)

    def test_registered_alias_and_exact_round_receipt(self):
        path = self.work / "trial/spring/round-1/candidate/frame.png"
        arm = dict(status="measured", first_ms=8, raw_ms=[8, 5, 3], warm_ms=4,
                   process_ms=20, controls={}, role="candidate", ticket="spring-000-1-candidate",
                   png_sha256=self.png(path, (2164, 1080)))
        row = dict(seed=17431, order=["cycles", "candidate"],
                   arms=dict(cycles=dict(status="incomplete"), candidate=arm))
        doc = dict(scene="spring", status="stopped", cap=96, rounds=[row], main=dict(status="blocked"))
        (path.parents[2] / "summary.json").write_text(json.dumps(doc))
        (self.root / "review.json").write_text(json.dumps(dict(spring=dict(path="trial/spring"))))
        scene = self.build("spring")
        self.assertTrue(scene["images"]["candidate"]["verified"])
        self.assertEqual(scene["rows"][0]["status"]["main"], "blocked")
        self.assertIn("Filmic", scene["images"]["candidate"]["caption"])
        arm["warm_ms"] = 8
        (path.parents[2] / "summary.json").write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "clocks"):
            report.make(self.root)


if __name__ == "__main__":
    unittest.main()
