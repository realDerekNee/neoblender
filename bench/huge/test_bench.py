"""CPU checks. Run with python -m unittest discover -s bench/huge."""

import unittest

import numpy as np
from run import build_time
from score import compare, passed, quality, resources


class GateTests(unittest.TestCase):
    def test_detail_cannot_be_traded_for_psnr(self):
        threshold = np.array([31, 0.9, 25])
        self.assertFalse(passed(np.array([35, 0.99, 24.99]), threshold))
        self.assertFalse(passed(np.array([np.nan, 1, 26]), threshold))
        self.assertTrue(passed(threshold, threshold))

    def test_constant_shift_fails_even_if_native_reference_shares_it(self):
        x = np.ones((21, 21, 3), dtype=np.float64) * 0.4
        native = x + 0.1
        scores = compare(native, x + 0.01, native, x)
        self.assertTrue(scores["own_pass"])
        self.assertFalse(scores["common_pass"])
        with self.assertRaises(ValueError):
            quality(x, x[:10])

    def test_simultaneous_builds_and_gaps(self):
        durations = build_time([[9, 12], [1, 5], [2, 3], [4, 7]])
        self.assertEqual(durations, {"bvh_ms": 9000, "window_ms": 11000})
        for bad in [[], [[0, 1]], [[1, 1]], [[4, 2]], [[1, float("inf")]]]:
            with self.assertRaises(ValueError):
                build_time(bad)

    def test_worst_memory_and_median_build(self):
        def row(m, b):
            return {"footprint": m, "metal": m, "bvh_ms": b}

        native = [row(4, 2), row(6, 4), row(5, 28)]
        other = [row(7, 7), row(9, 5), row(8, 6)]
        r = resources(native, other, 10)
        self.assertEqual((r["metal"], r["c_metal"]), (6, 7))
        self.assertEqual((r["build_ms"], r["c_build_ms"]), (4, 6))
        self.assertTrue(r["resources"])
        self.assertFalse(resources(native, other, 5)["resources"])
        self.assertFalse(resources(other, native, 10)["resources"])


class AuditTests(unittest.TestCase):
    def test_signed_energy_and_local_blocks(self):
        from audit import linear

        ref = np.ones((16, 16, 3))
        sample = ref.copy()
        sample[:4, :4] *= 0.9
        stats = linear(sample, ref)
        self.assertLess(abs(stats["signed"]), 1)
        self.assertAlmostEqual(stats["worst_block"], 10)
        self.assertFalse(stats["passed"])
        self.assertTrue(linear(ref, ref)["passed"])
        sample[9, 3, 2] = np.nan
        with self.assertRaises(ValueError):
            linear(sample, ref)

    def test_watch_spikes_without_suppressing_light_sources(self):
        from audit import anomalies, recurring

        img = np.ones((16, 16, 3))
        img[4, 4] = 50
        img[10, 10:12] = 100
        img[7, 8, 0] = -0.5
        self.assertEqual(anomalies(img), {"isolated": 1, "negative": 1, "nonfinite": 0})
        self.assertEqual(
            recurring(img, img), {"count": 1, "same_pixel": 1, "supported": 1}
        )

    def test_cross_and_recorded_gate(self):
        from audit import cross, gate

        q = np.array([33.0, 0.94, 28.0])
        self.assertFalse(gate(q, q + [0.0, 0.00001, 0.0], 1.0, 2.0))
        self.assertTrue(gate(q, q, 2.0, 2.0))
        self.assertFalse(gate(q, q, 2.01, 2.0))
        a = np.ones((15, 15, 3))
        self.assertFalse(gate(q, q, cross(a, a * 0.95, a * 1.05), 2.0))

    def test_first_frame_is_not_a_warm_median(self):
        import json
        import tempfile
        from pathlib import Path

        from audit import SEEDS, measurements

        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)

            def set_runs(reps):
                data = {
                    "audit": True,
                    "w": 1920,
                    "h": 1080,
                    "prep_ms": 55,
                    "rows": [{"samples": 32, "seed": k, "ms": reps} for k in SEEDS],
                }
                (f / "result.json").write_text(json.dumps(data))

            set_runs([130.0, 17.0, 21.0, 19.0])
            stats = measurements(f)
            self.assertEqual(stats["first"], 185)
            self.assertEqual(stats["steady"], 19)
            set_runs([17.0, 21.0, 19.0])
            with self.assertRaises(ValueError):
                measurements(f)


class FirstFrameTests(unittest.TestCase):
    def test_reject_warm_or_mismatched_runs(self):
        from unittest.mock import patch

        from first_frames import capture

        original = {
            "backend": "cycles",
            "scene": "groom",
            "w": 1920,
            "h": 1080,
            "audit": True,
            "clean": True,
            "filtered": False,
            "oidn": False,
            "settings": {"max_bounces": 1},
            "device": ["GPU"],
            "near": 5.3,
            "prep_ms": 12.5,
            "rows": [{"samples": 32, "seed": 17431, "ms": [150.0]}],
            "sweep": [[32, 17431, 1]],
        }

        def trial(**changes):
            with (
                patch("first_frames.read", return_value={**original, **changes}),
                patch("first_frames.rgb"),
                patch("first_frames.hdr"),
            ):
                return capture("groom", 17431, "cycles", original)

        self.assertEqual(trial()[0], 162.5)
        for change in [
            {"near": 0.1},
            {"settings": {"max_bounces": 2}},
            {"device": ["CPU"]},
            {"sweep": [[32, 17431, 4]]},
            {"prep_ms": float("nan")},
            {"filtered": True},
            {"rows": [{"samples": 32, "seed": 17431, "ms": [150.0, 80.0]}]},
        ]:
            with self.assertRaises(ValueError):
                trial(**change)
