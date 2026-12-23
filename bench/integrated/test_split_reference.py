"""Exercise acceptance and common ways a disjoint reference can silently become invalid."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from summary import split_reference_checks


class SplitReference(unittest.TestCase):
    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name) / "r11"
        self.d = self.root / "independent" / "classroom"
        self.d.mkdir(parents=True)
        (self.root / "revision.txt").write_text("fixture")
        self.row = dict(scene="classroom", recipe="neo_80")
        self.inputs = dict(source="classroom", reference_only=True, local_spp=512,
                           local_seeds=list(range(16)), seeds=list(range(100, 276)), cross_db=40.07,
                           locals_head="fixture", spp_per_side=2816)
        self.streams = dict(cross_db=40.4, profile="scene", local_each=256, auxiliary_each=2816,
                            spp_each=3072, groups_sha256=["x", "y"],
                            seeds=[list(range(k, 16, 2)) + list(range(100+k, 276, 2)) for k in (0, 1)])
        self.write("check", self.inputs)
        self.write("streams", self.streams)
        self.write("ocio", [dict(max=1, mae=1e-5)] * 3)
        self.scores()

    def write(self, title, data):
        (self.d / (title + ".json")).write_text(json.dumps(data))

    def scores(self, **override):
        for name, prefixes in [("scores", ("A", "B", "local")), ("combined", ("A", "B"))]:
            with (self.d / (name + ".csv")).open("w") as f:
                q = {k + "_" + m: 1.0 for k in prefixes for m in ("psnr", "ssim", "detail")}
                w = csv.DictWriter(f, fieldnames=["trial", *q], extrasaction="ignore")
                w.writeheader()
                w.writerow(dict(q, trial="cycles_32"))
                w.writerow(dict(q, trial="neo_80", **override))

    def gate(self):
        return split_reference_checks(self.root, self.row)

    def test_reference_must_be_complete(self):
        self.assertTrue(self.gate())
        (self.d / "scores.csv").unlink()
        self.assertIsNone(self.gate())

    def test_strict_boundary_and_finite(self):
        for db in [40.0, 39.9999, float("nan"), float("inf")]:
            self.write("streams", dict(self.streams, cross_db=db))
            self.assertFalse(self.gate())

    def test_overlap_and_timed_seed_rejected(self):
        self.streams["seeds"][0][0] = 1
        self.write("streams", self.streams)
        self.assertFalse(self.gate())
        self.inputs["local_seeds"][0] = self.streams["seeds"][0][0] = 42
        self.write("streams", self.streams)
        self.write("check", self.inputs)
        self.assertFalse(self.gate())

    def test_each_view_and_metric_matters(self):
        for prefix in ("A", "B", "local"):
            for field in ("psnr", "ssim", "detail"):
                self.scores(**{prefix + "_" + field: 0.99})
                self.assertFalse(self.gate())
