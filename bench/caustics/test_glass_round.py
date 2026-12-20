"""Cold first-frame receipts, eligibility and isolated GPU pass counters."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from glass import allow_neo, strip_join
from glass_round import criteria, profile
from glass_summary import (
    featured,
    material_qualification,
    scope,
    select,
    water_triplets,
)
from PIL import Image


def result(tag, ms, cap=3072, role="registered", misses=""):
    return {
        "tag": tag,
        "neo_ms": ms,
        "role": role,
        "cycles_cap": cap,
        "misses": misses,
        "ratio_if_qualified": "" if misses else "5",
    }


class TestStrictSelection(unittest.TestCase):
    def test_reference_level_cannot_be_bought_with_lower_quality(self):
        records = [
            result("speed", 50, misses="receiver"),
            result("ok", 700),
            result("wrongseed", 20, role="diagnostic"),
            result("orig", 10, role="original"),
            result("better", 1500, 8192),
            result("equal", 850),
        ]
        allowed = {r["tag"] for r in records}
        self.assertEqual(select(records, allowed, 3072)["tag"], "ok")
        self.assertEqual(select(records, allowed)["tag"], "better")
        self.assertIsNone(select(records, allowed, 6144))
        self.assertIsNone(select(records, {"speed"}))

    def test_prevent_any_regression_and_both_width_tests(self):
        a = dict(scene="water", tag="p", role="previous", seed=42, w="1920", **dict.fromkeys(criteria, "1"))
        b = dict(a, tag="b", role="registered", subject=".99999")
        c = dict(a, tag="c", role="registered", seed=171)
        d = dict(a, tag="d", role="registered", edge="1.01")
        pts = [a, b, c, d]
        edges = {(r["tag"], key): {"median_delta_width": "-0.01"} for r in pts for key in ("right9", "all")}
        edges["p", "right9"]["median_delta_width"] = "0.001"
        edges["b", "all"]["median_delta_width"] = "0.001"
        self.assertEqual(scope(pts, set(), edges), {"p", "d"})
        self.assertEqual(scope(pts, set(), edges, protect=False), {"p", "b", "d"})
        self.assertEqual(scope(pts, set(), edges, protect=False, sharp=True), {"d"})
        self.assertEqual(scope([dict(r, w="640") for r in pts], {"b", "d"}, edges), {"d"})

    def test_drop_five_pass_speed_when_material_gate_fails(self):
        raw = dict(result("a", 1), scene="water", w="640")
        high = dict(raw, w="1920")
        edges = {("a", "right9"): {"median_delta_width": "-0.1"}, ("a", "all"): {"median_delta_width": "0.1"}}
        out = list(material_qualification([raw, high], set(), edges))
        self.assertEqual([r["material_misses"] for r in out], ["dual_reference_11", "width_all"])
        self.assertTrue(all(r["ratio_if_qualified"] == "" for r in out))
        self.assertTrue(raw["ratio_if_qualified"])
        self.assertTrue(next(material_qualification([raw], {"a"}, edges))["ratio_if_qualified"])

    def test_one_missing_or_failed_additional_seed_excludes_a_triplet(self):
        raw = dict(result("case-42-1", 1500), scene="water", w="1920", material_misses="")
        a = dict(
            raw, tag="case-171-1", role="diagnostic", ratio_if_qualified="", material_misses="diagnostic"
        )
        b = dict(a, tag="case-353-1")
        self.assertEqual(list(water_triplets([raw, a])), [])
        self.assertEqual(list(water_triplets([raw, a, b])), [raw])
        self.assertEqual(list(water_triplets([raw, a, dict(b, misses="receiver")])), [])
        self.assertEqual(list(water_triplets([raw, a, dict(b, material_misses="diagnostic width_all")])), [])

    def test_retired_limits_do_not_enter_the_queue(self):
        allow_neo("ring", 640, [3072], 171, True)
        allow_neo("perfume_glass", 1280, [3072], 42, True)
        for spec in [
            ("ring", 1920, [512, 3072], 171, True),
            ("perfume_glass", 1280, [3072], 42, False),
            ("water", 640, [4096], 42, True),
            ("ring", 640, [8192], 42, True),
        ]:
            with self.assertRaises(ValueError):
                allow_neo(*spec)

    def test_hd_water_headline_never_substitutes_a_softer_frame(self):
        other = {"scene": "whisky", "w": "1920", "policy": "matched", "ratio": "4.1"}
        soft = dict(other, scene="water", ratio="12")
        sharp = dict(soft, policy="sharp", ratio="4")
        self.assertEqual(list(featured([soft, sharp, other])), [sharp, other])
        sharp["ratio"] = ""
        self.assertEqual(next(featured([soft, sharp]))["ratio"], "")

    def test_diagnostic_strips_keep_original_columns_and_require_all_receipts(self):
        with TemporaryDirectory(dir=".") as d:
            dest = Path(d) / "water" / "cycles"
            dest.mkdir(parents=True)
            for i in range(8):
                x0 = max(0, 240 * i - 30)
                x1 = min(1920, 240 * (i + 1) + 30)
                pic = Image.new("RGB", (x1 - x0, 1080), "red")
                pic.paste((0, i * 30, 0), (240 * i - x0, 0, 240 * (i + 1) - x0, 1080))
                pic.save(dest / f"strip{i}.png")
                rec = {
                    "x0": x0,
                    "x1": x1,
                    "stage": f"strip{i}",
                    "seed": 42,
                    "scene": "water",
                    "w": 1920,
                    "h": 1080,
                    "device": "metal",
                    "spp": 8192,
                    "count": 8192,
                    "offset": 0,
                    "denoise": True,
                    "threshold": 0.01,
                    "ms": 42,
                }
                strip_join(dest)
                self.assertFalse((dest / "windowed.json").is_file())
                (dest / f"strip{i}.json").write_text(json.dumps(rec))
            strip_join(dest)
            with Image.open(dest / "windowed.png") as combined:
                self.assertEqual(combined.size, (1920, 1080))
                for x in range(1920):
                    self.assertEqual(combined.getpixel((x, 0)), (0, 30 * (x // 240), 0))
            info = json.loads((dest / "windowed.json").read_text())
            self.assertTrue(info["diagnostic"])
            self.assertNotIn("ms", info)

    def test_exclude_auxiliary_guides_and_keep_first_denoise(self):
        m = {
            "scene": "ring",
            "tag": "unit",
            "w": 640,
            "h": 360,
            "spp": 1024,
            "first_ms": 200,
            "first_denoise_ms": 20,
            "denoise_ms": 1,
        }
        record = profile(
            m,
            """hb: gpu kernel 100.0 ms
hb: gpu guide 5.0 ms
hb: metal library 50.1 ms
hb: eye checks 2.0 ms
hb: parallel oidn 45.0 ms (execute)
nb: eye samples 10000000
hb: gpu kernel 1 ms""",
        )
        self.assertEqual(record["gpu_walk_ms"], 95)
        self.assertEqual(record["ns_per_sample"], 9.5)
        self.assertEqual(record["eye_ns_ex_checks"], 9.3)
        self.assertEqual(record["metal_library_ms"], 50.1)
        self.assertEqual(record["parallel_plan_ms"], 45)
        self.assertEqual(record["denoise_ms"], 20)
        self.assertEqual(profile(m, "")["metal_library_ms"], "")


if __name__ == "__main__":
    unittest.main()
