"""Reject mismatched bias settings and unpaired measurements before comparing energy."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from compare_controls import PROFILES, spikes, validate
from run import require_panoramas
from score import check_transport


class MatchedTests(unittest.TestCase):
    def setUp(self):
        self.jobs = {}
        for engine in ("cycles", "neo"):
            for name, (off_i, off_g) in PROFILES.items():
                self.jobs[engine, name] = dict(
                    profile=name,
                    applied_profile=name,
                    ref=True,
                    probe=True,
                    name="room",
                    height=1080,
                    width=1920,
                    exposure=0.3,
                    spp=32,
                    seeds=[42, 83],
                    source_controls=[5.5, 3.0, 1.2],
                    controls=[5.5, 0 if off_i else 3.0, 0 if off_g else 1.2],
                )

    def test_missing_panorama(self):
        with tempfile.TemporaryDirectory(dir=Path("target")) as tmp:
            base = Path(tmp)
            scene = base / "scene.json"
            scene.write_text(json.dumps({"environment": {}}))
            require_panoramas(base)
            for field, name in (("camera_panorama", "camera.hdr"), ("hdri_path", "world.hdr")):
                scene.write_text(json.dumps({"environment": {field: True}}))
                with self.assertRaisesRegex(ValueError, name):
                    require_panoramas(base)
                (base / name).touch()
                with self.assertRaisesRegex(ValueError, name):
                    require_panoramas(base)
                (base / name).write_bytes(b"input")
                require_panoramas(base)

    def test_all_four(self):
        validate(self.jobs)

    def test_partial_matrix(self):
        del self.jobs["neo", "physical"]
        with self.assertRaises(ValueError):
            validate(self.jobs)

    def test_mismatches(self):
        for key, value in [
            ("profile", "scene"),
            ("controls", [0, 0, 0]),
            ("controls", [5.5, 0, 1.2]),
            ("source_controls", [5.5, 10, 1]),
            ("seeds", [42, 42]),
            ("denoiser", "oidn"),
            ("light_sampling", "projected"),
            ("smooth_falloff", False),
            ("exposure", 0),
            ("region", [0, 0, 48, 48]),
        ]:
            with self.subTest(key=key, value=value):
                jobs = self.jobs.copy()
                jobs["neo", "physical"] = {**jobs["neo", "physical"], key: value}
                with self.assertRaises(ValueError):
                    validate(jobs)

    def test_speed_gate_rejects_mixed_profiles(self):
        source = check_transport(self.jobs["neo", "scene"])
        self.assertEqual(check_transport({}, source), source)
        physical = self.jobs["cycles", "physical"]
        with self.assertRaises(ValueError):
            check_transport(physical, source)
        with self.assertRaises(ValueError):
            check_transport({}, check_transport(physical))
        with self.assertRaises(ValueError):
            check_transport(physical, check_transport({}))
        wrong = dict(self.jobs["cycles", "scene"], source_controls=[5.5, 3, 1], controls=[5.5, 3, 1])
        with self.assertRaises(ValueError):
            check_transport(wrong, source)

    def test_isolated(self):
        img = np.zeros((8, 8, 3), "f")
        img[0, 0] = 1
        img[3, 3:5] = 1
        img[-1, -1] = 1e-5
        self.assertEqual(spikes(img), 1)
