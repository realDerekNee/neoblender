"""Cold first-frame receipts, eligibility and isolated GPU pass counters."""

import unittest

from glass_round import criteria, profile
from glass_summary import scope, select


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
