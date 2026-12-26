"""Offline checks for the matched production runner."""
from pathlib import Path
import unittest
from unittest.mock import patch

import production as p


FRAME = """hb: adaptive after   80 spp:  12.5% of pixels still active
nb: active 125/1000 after 80
nb: texture bands=6000 max_paths=11520 max_ms=1.2345 compact=true
nb: commands n=6000 p50=0.56 p99=2.11 max=3.22 span=3.2200 ms
"""


class ProductionTests(unittest.TestCase):
    def test_exact_active_count_and_two_warm_frames(self):
        receipt = p.adaptive_receipt(FRAME * 2 + FRAME.replace("125/1000", "401/1000"), 1000)
        self.assertEqual(receipt["actual_mean_spp"], [82, 82, 80 + 16*401/1000])
        self.assertEqual(receipt["trace_peak_ms"], [3.22]*3)
        self.assertEqual(receipt["texture_band_peak_ms"], [1.2345]*3)

    def test_missing_or_invalid_camera_check_fails(self):
        for bad in ("", FRAME.replace("125/", "1001/"), FRAME.replace("after 80", "after 64"),
                    FRAME.replace("1.2345", "12.01"), FRAME.replace("3.2200", "100.00"),
                    FRAME.replace("nb: active", "no active")):
            with self.assertRaises(ValueError):
                p.adaptive_receipt(FRAME * 2 + bad, 1000)

    def test_production_control_drift_fails(self):
        for name in p.SCENES:
            target = p.projects.TARGETS[name]
            controls = dict(zip(p.DEPTH + p.CLAMP, target["bounces"] + target["clamp_and_glossy"]))
            controls.update(caustics_reflective=True, caustics_refractive=True, use_light_tree=False)
            transport = dict(target, **controls, scene_film_exposure=1, pixel_filter_type="GAUSSIAN",
                             filter_width=1.5, layers=[["scene", True, 0]])
            spec = dict(width=target["res"][0], height=1080, frame=1, camera=dict(id=target["camera"]),
                        exposure=target["exposure"], cycles=controls, limits=dict(source_filter="GAUSSIAN", width=1.5))
            p.validate_scene(spec, transport)
            for field, wrong in (("compositor", True), ("camera", "other"), ("filter_width", 2),
                                 ("layers", [["scene", True, 48]]), ("max_bounces", 1),
                                 ("sample_clamp_indirect", 0)):
                with self.assertRaises(ValueError):
                    p.validate_scene(spec, dict(transport, **{field: wrong}))

    @patch("production.setup_reference", return_value={})
    @patch("production.project", return_value=(Path("test.blend"), {}))
    @patch("production.CheckedQueue")
    def test_offline_never_claims_ticket(self, queue, project, ref):
        with patch("sys.argv", ["production.py", "--scene", "monster", "--offline"]):
            p.main()
        queue.assert_not_called()
        ref.assert_called_once()
        project.assert_called_once()


if __name__ == "__main__":
    unittest.main()
