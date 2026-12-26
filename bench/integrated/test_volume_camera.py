import unittest
from unittest.mock import patch

import numpy as np
import release_policy
from scene_profile import CONTROLS, LIMITS
from volume_camera import request, verify, windows


class VolumeCamera(unittest.TestCase):
    def test_native_request_follows_release_plan(self):
        saved = dict.fromkeys(CONTROLS + LIMITS, 0)
        saved.update(
            caustics_reflective=True,
            caustics_refractive=True,
            min_light_bounces=0,
            min_transparent_bounces=0,
        )
        with (
            patch.object(release_policy, "NOISE_TARGET", 0.13),
            patch.object(release_policy, "CAMERA_CAP", 16),
        ):
            cap, env = request(8, 8, saved)
            self.assertEqual(cap, 16)
            self.assertEqual(env["NB_UNIFORM_CAMERA"], 1)
            self.assertEqual(env["NB_INSTANCED_NOISE"], 0.13)
            for k in ("NB_ADAPTIVE", "NB_STILL_EXACT_GUIDES", "HB_STILL_EXACT_GUIDES"):
                self.assertEqual(env[k], 0)
            receipt = {
                "cap": cap,
                "target": 0.13,
                "pilot": 16, "minimum": 16, "step": 16, "estimator": "cycles_half", "exposure": 1.,
                "histogram": [0] * 16 + [64],
            }
            self.assertEqual(verify(receipt, 8, 8, cap), 16)
            for bad in (
                {"cap": 8},
                {"pilot": 2},
                {"histogram": [0] * 5 + [64] + [0] * 11},
                {"target": 0.4},
                {"histogram": [64] + [0] * 16},
                {"histogram": [0] * 17},
            ):
                with self.assertRaises(ValueError):
                    verify(dict(receipt, **bad), 8, 8, cap)

    def test_rejects_local_errors_even_if_one_metric_improves(self):
        plan = {
            "width": 4,
            "height": 3,
            "windows": [["edge", 0, 0, 2, 1], ["fog", 2, 2, 2, 1]],
        }
        ref = np.zeros((3, 4, 3), np.uint8)
        a, b = ref.copy(), ref.copy()
        a[0, 0, 0] = 255
        b[0, :2, 0] = 128
        a[2, 2:, 0] = 128
        b[2, 2, 0] = 255
        self.assertEqual(
            [r["passed"] for r in windows(plan, a, b, ref)], [False, False]
        )
        self.assertFalse(any(r["passed"] for r in windows(plan, b, b, ref)))
        ref[:, ::2, 1] = 128
        b[:, ::2, 1] = 128
        self.assertTrue(all(r["passed"] for r in windows(plan, b, b, ref)))
        self.assertFalse(any(r["passed"] for r in windows(plan, a, b, ref)))
        with self.assertRaises(ValueError):
            windows(plan, a[::2], b, ref)
