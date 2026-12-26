"""CPU-only product runner checks with temporary fixtures. Never launch Blender, Metal or the queue."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import product_stills as s


class ProductPairs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()

    def test_trace_bands_preserve_limits_and_phone_receipt(self):
        actual = s.product_flags("phone_dark")
        self.assertEqual(actual["NB_CORE_TRACE_PATHS"], "65536")
        for name in ("speaker_light", "perfume_glass"):
            self.assertEqual(s.product_flags(name), dict(actual, NB_CORE_TRACE_PATHS="32768"))
        self.assertEqual(actual, s.stills.FLAGS)

    def test_registered_caps_can_stop_before_ceiling(self):
        for name, cap in (("phone_dark", 256), ("perfume_glass", 128), ("speaker_light", 128)):
            _, job = s.products.jobs(name)
            self.assertEqual(job["size"], [1280, 720])
            self.assertEqual(job["cycles"], cap)
            self.assertEqual(job["seeds"][0], 365)
            self.assertLess(s.compare.preflight(job)["pilot"], cap)
        self.assertEqual(s.products.ALIASES["speaker"], "speaker_light")

    def test_different_grid_refused_before_opening_pixels(self):
        original, job = s.products.jobs("perfume_glass")
        path = self.base / "cycles-references-v2/perfume_glass/5.3.0-02f0899d78e3/000/k/manifest.json"
        path.parent.mkdir(parents=True)
        s.write(path, dict(keys=dict(settings=dict(size=[1920, 1080]))))
        with patch.object(s.reference_cache, "Entry", side_effect=AssertionError("unexpected reference read")):
            self.assertEqual(s.reference(None, original, job, self.base)["status"], "missing")

    def test_no_timing_with_missing_or_failed_capture(self):
        for state, ref in (("stopped", {"convergence": {"above_floor": True}}),
                           ("captured", {"status": "missing"}), ("captured", {"convergence": {"above_floor": False}})):
            s.write(self.base / "summary.json", dict(status=state, phase="capture", reference=ref))
            with self.assertRaisesRegex(ValueError, "need a complete capture"):
                s.timing_gate(self.base, {})

    def test_single_cycles_worker_keeps_settings_and_original(self):
        original = s.HERE / "blender_job.py"
        src = original.read_text()
        worker = s.cycles_script(self.base, 1)
        self.assertEqual(worker.read_text(), src.replace('else (job["cycles"],3))', 'else (job["cycles"],1))'))
        self.assertEqual(original.read_text(), src)
        self.assertEqual(s.cycles_script(self.base, 3), original)
        self.assertTrue((worker.parents[1] / "integrated/cycles_policy.py").is_file())

    def test_guard_required_and_no_other_side(self):
        candidate = self.base / "candidate"
        candidate.mkdir()
        binary = candidate / "gpu_bench"
        binary.write_text("BENCH_HOT CAMERA_RECEIPT NB_REVIEW_DEVICE NB_REVIEW_COMMANDS NB_REVIEW_LIMIT")
        binary.chmod(0o700)
        self.assertEqual(s.binary_at(self.base), binary)
        self.assertEqual(s.binary_at(candidate), binary)
        with patch.object(s, "OLD_BENCH", s.digest(binary)), self.assertRaisesRegex(ValueError, "replay"):
            s.binary_at(self.base)
        binary.write_text("unguarded")
        with self.assertRaisesRegex(ValueError, "guarded"):
            s.binary_at(candidate)

    def test_missing_reference_gives_crops_without_a_verdict(self):
        _, job = s.products.jobs("perfume_glass")
        for role in s.ROLES:
            folder = self.base / role
            folder.mkdir()
            Image.new("RGB", (1280, 720), (24, 41, 85)).save(folder / "frame.png")
        row = dict(arms={})
        s.compare_images(SimpleNamespace(job=job), self.base, row)
        self.assertIsNone(row["quality"])
        self.assertNotIn("linear_pass", row)
        self.assertIn("Bottle interior", [b[0] for b in row["boxes"]])
        self.assertTrue((self.base / "detail-100.png").exists())

    def test_displayed_capture_has_no_timing(self):
        report = dict(inputs={}, tickets={})
        @contextmanager
        def take(name):
            report["tickets"][name] = dict(contested=True)
            yield SimpleNamespace()

        def fake_cycles(ctx, ticket, dest, *args):
            np.ones((2, 3, 3), dtype="<f4").tofile(dest)
            return s.digest(dest), dict(actual_mean_spp=None), [4.5]

        def display(ticket, tag, films):
            Image.new("RGB", (3, 2)).save(self.base / "cycles/frame.png")

        ctx = SimpleNamespace(summary=report, cfg={}, env={}, label="test-000", queue=SimpleNamespace(take=take),
                              shape=(2, 3, 3), w=3, h=2, display=display)
        arm = {}
        with patch.object(s.stills, "check_build"), patch.object(s, "cycles", fake_cycles):
            s.collect(ctx, self.base, 365, "cycles", 1, 1, None, arm)
        self.assertEqual(arm["status"], "captured")
        self.assertFalse(arm["timing_valid"])
        self.assertTrue(arm["contested"])
        self.assertFalse(set(arm).intersection(("raw_ms", "process_ms", "linear")))
        self.assertEqual(list(report["tickets"]), ["test-000-1-cycles", "test-000-1-cycles-display"])


if __name__ == "__main__":
    unittest.main()
