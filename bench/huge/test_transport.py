"""Regression checks for optional composition and linear response measurements."""

import unittest

import numpy as np
from native_score import require_project_compositor
from transport import variant
from transport_score import response


class CompositorTests(unittest.TestCase):
    def test_gpu_or_missing_device_cannot_score(self):
        job = {
            "args": {"compositor": "project"},
            "requested": "project",
            "project_device": ["CPU", "AUTO"],
            "configured": ["CPU", "AUTO"],
        }
        require_project_compositor(job)
        require_project_compositor({"args": {}})
        for key in ("requested", "project_device", "configured"):
            partial = job.copy()
            del partial[key]
            with self.assertRaises(ValueError):
                require_project_compositor(partial)
            with self.assertRaises(ValueError):
                require_project_compositor(
                    {**job, key: "gpu" if key == "requested" else ["GPU", "FULL"]}
                )
        with self.assertRaises(ValueError):
            require_project_compositor({**job, "args": {"compositor": "gpu"}})


class TransportTests(unittest.TestCase):
    def test_response_cancels_background_but_not_missing_scatter(self):
        bg = np.ones((2, 8, 8, 3))
        change = np.zeros_like(bg)
        change[:, :4] = 2
        ref = bg + change, bg
        same = response((ref[0] + 1, ref[1] + 1), ref)
        self.assertEqual(same["error_pct_of_effect"], 0)
        self.assertEqual(same["signed_response_gain"], 1)
        self.assertGreater(same["on"]["nrmse"], 0)
        missing = response((bg, bg), ref)
        self.assertAlmostEqual(missing["error_pct_of_effect"], 100)
        self.assertEqual(missing["signed_response_gain"], 0)
        with self.assertRaises(ValueError):
            response(ref, (bg, bg))

    def test_direct_control_keeps_original_medium(self):
        spec = {
            "camera": [[0, 0, 0, 0] for _ in range(8)],
            "materials": [{"density": 3}],
        }
        spec["camera"][7] = [8, 1, 0.5, 1.5]
        job = {"probe": "medium", "roi": [0, 0, 8, 8]}
        variant(spec, job, "original")
        self.assertEqual(spec["camera"][7][1], 1)
        job["direct_only"] = True
        variant(spec, job, "original")
        self.assertEqual(spec["camera"][7], [8, 0, 0.5, 1.5])
        self.assertEqual(spec["materials"], [{"density": 3}])
        with self.assertRaises(ValueError):
            variant(spec, {**job, "probe": "sss"}, "original")

    def test_varying_density_uses_original_fac(self):
        ops = [
            ["constant", 0, [], [[0] * 4]],
            ["noise", 2, [], []],
            ["constant", 0, [], [[3] * 4]],
        ]
        sockets = [0, 1, 0, 2]
        spec = {
            "materials": [
                {
                    "name": "Smoke",
                    "node_graph": {"ops": ops, "leaves": [[13, 0, sockets]]},
                }
            ]
        }
        variant(spec, {"probe": "medium", "roi": [20, 40, 80, 96]}, "varying")
        self.assertEqual(sockets, [0, 1, 0, 4])
        self.assertEqual(
            ops[3:], [["math", 4, [1, 2, 2], []], ["math", 12, [3, 0, 0], []]]
        )
        self.assertEqual(spec["border"], [20, 40, 80, 96])
