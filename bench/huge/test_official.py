"""Small deterministic CPU checks for the R3 input and evidence contracts."""

import unittest
from pathlib import Path

import numpy as np
from night_review import explain, thresholds
from official import scripts_allowed
from project_score import bias, geometry, match, timing, validate_transport
from window_truth import integrate


class Official(unittest.TestCase):
    def test_unrecognized_blend_never_runs_scripts(self):
        for key in ("sprite", "barber", "shot", "junk", "unknown"):
            with self.assertRaises(ValueError):
                scripts_allowed(key, Path("/unused"), "changed")

    def test_tier(self):
        rows = [
            {"spp": spp, "seed": k, "ms": t}
            for spp, k, t in [
                (32, 17431, [200, 11, 12, 8]),
                (32, 69061, [22]),
                (32, 91387, [23]),
                (128, 233, [44]),
                (128, 9941, [55]),
            ]
        ]
        self.assertEqual(timing(rows), (200, 11))
        rows[4]["seed"] = 17431
        with self.assertRaises(ValueError):
            timing(rows)
        rows[4]["seed"] = 9941
        rows[0]["ms"][2] = float("inf")
        with self.assertRaises(ValueError):
            timing(rows)

    def test_short_pair_is_never_a_convergence_sweep(self):
        shots = [{"ms": [900, 600], "spp": 32, "seed": 17431}]
        self.assertEqual(timing(shots, paired_only=True), (900, 600))
        with self.assertRaises(ValueError):
            timing(shots)
        shots[0]["spp"] = 128
        with self.assertRaises(ValueError):
            timing(shots, paired_only=True)

    def test_layers(self):
        settings = {
            "backend": "GPU",
            "rt": "ON",
            "use_adaptive_sampling": False,
            "use_denoising": False,
            "res": [2578, 1080],
            "layers": [["Foreground", True, 0], ["Fog", True, 0]],
        }
        validate_transport(settings)
        settings["layers"][1][-1] = 1
        with self.assertRaises(ValueError):
            validate_transport(settings)

    def test_no_unmodified_control_or_geometry_drift(self):
        ref = [1, 22, 0, 0, 0, 0, 42142, 32930]
        changed = [1, 22, 0, 0, 1, 22, 42142, 32930]
        geometry(ref, changed)
        with self.assertRaises(ValueError):
            geometry(ref, ref)
        changed[-1] -= 1
        with self.assertRaises(ValueError):
            geometry(ref, changed)

    def test_widescreen_includes_last_pixel(self):
        ref = np.ones((17, 38, 3))
        self.assertTrue(bias(ref, ref)["passed"])
        altered = ref.copy()
        altered[-1, -1] = 4
        self.assertFalse(bias(altered, ref)["passed"])

    def test_dual_reference_gates(self):
        a = {"full": [[31, 0.95, 29]] * 2, "crop": [[28, 0.93, 24]] * 2, "split": 32.0}
        self.assertTrue(match(a, a))
        worse = {**a, "crop": [a["crop"][0], [28, 0.93, 23.99]]}
        self.assertFalse(match(worse, a))
        self.assertFalse(match({**a, "split": 32.01}, a))


class Night(unittest.TestCase):
    def test_threshold_is_not_visibility(self):
        for val, local, limit, n, reason in [
            (1, 1, 0, 1, "local"),
            (1, 0, 1, 1, "global"),
            (1, 1, 1, 1, "both"),
            (1, 0, 0, 2, "neighbor"),
            (1, 0, 0, 1, "flag"),
        ]:
            self.assertEqual(explain(val, local, limit, n), reason)
        img = np.ones((16, 16, 3))
        img[7, 8] = 8
        self.assertFalse(thresholds(img)[-1][7, 8])
        img[7, 8] += 1e-7
        self.assertTrue(thresholds(img)[-1][7, 8])
        img[7, 7] = 9
        self.assertFalse(thresholds(img)[-1][7, 8])

    def test_camera_occlusion_and_emission(self):
        axes = np.eye(3)
        camera = (np.zeros(3), *axes)
        emissive = [-1, -1, 2, 4, 4, 3, 35, 2.0]
        blocker = [-1, -1, 1, 0.5, 4, 1.5, 1, 0.0]
        boxes = np.array([emissive, blocker], float)
        for order in (boxes, boxes[::-1]):
            self.assertEqual(integrate(order, camera, [960, 539], 32), (1.0, 0.5, 35))
        self.assertEqual(integrate(boxes[:1], camera, [960, 539], 32), (2.0, 1.0, 35))
