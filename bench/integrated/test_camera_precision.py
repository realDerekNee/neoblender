"""The film contract is independent of the exporter and the measured result."""
import math
import unittest
from unittest.mock import patch

from paired_instance import check_sampling
from release_policy import camera_plan, camera_precision, camera_parameters, camera_env


class CameraPrecision(unittest.TestCase):
    def setUp(self):
        self.film = dict(res=[320, 96], layers=[["Combined", True, 0]])
        self.adaptive = dict(use_adaptive_sampling=True, adaptive_threshold=.01, samples=32)

    def test_cap_and_threshold_are_camera_inputs(self):
        self.assertEqual(camera_precision({}), (48, .17))
        for n in (1, 32, 70, 93, 256, 1024, 4096, 8192):
            controls = dict(self.adaptive, **self.film, samples=n, scene="ignored")
            self.assertEqual(camera_precision(controls), (n, .01))
            self.assertEqual(camera_plan(controls), (n, True))
            self.assertEqual(camera_parameters(controls, n), (.01, 64, min(n, 80), 1.))
            self.assertEqual(camera_precision(dict(controls, use_adaptive_sampling=False))[0], n)
        with self.assertRaises(ValueError):
            camera_precision(dict(use_adaptive_sampling=True, adaptive_threshold=.01))
        for value in (0, .01, .05, .8, 1):
            self.assertEqual(camera_precision(dict(self.adaptive, adaptive_threshold=value)), (32, value))
        self.assertEqual(camera_parameters(dict(self.adaptive, adaptive_threshold=0),8192)[:3],(.001,128,144))

    def test_automatic_boundary_and_explicit_requests_survive_transport(self):
        for low, first in [(4, 16), (14, 16), (15, 32), (30, 32), (31, 48), (62, 64), (63, 80), (64, 80)]:
            profile = dict(self.adaptive, samples=113, adaptive_min_samples=low, film_exposure=.75)
            self.assertEqual(camera_parameters(profile, 113), (.01, low, first, .75))
            self.assertEqual(camera_env(profile, 113), dict(NB_INSTANCED_NOISE=.01,
                NB_CAMERA_MIN_SAMPLES=low, NB_CAMERA_EXPOSURE=.75))
        fixed = dict(self.adaptive, use_adaptive_sampling=False, samples=256)
        self.assertEqual(camera_parameters(fixed, 256)[1:3], (256, 256))

    def test_invalid_request_is_not_an_implicit_default(self):
        for k, cases in (("adaptive_threshold", (False, -1, 1.1, math.inf, math.nan, "0.05", None)),
                         ("samples", (False, 0, -1, 32.1, 8193, "32")),
                         ("adaptive_min_samples", (False, -1, math.nan, 3.5)),
                         ("film_exposure", (False, -1, math.inf)),
                         ("use_adaptive_sampling", (0, 1, "True", None))):
            for value in cases:
                with self.subTest(k=k, value=value), self.assertRaises(ValueError):
                    camera_precision(dict(self.adaptive, **{k: value}))

    @patch.dict("os.environ", NB_INSTANCED_DETAIL="0")
    def test_receipt_rejects_base_target_and_supports_layer_override(self):
        _, goal = camera_precision(self.adaptive)
        counts = [0] * 13
        counts[12] = 2
        frame = dict(min=12, max=12, mean=12, histogram=counts, cap=12, minimum=64, step=16, pilot=12, target=goal, exposure=1.)
        trace = dict(width=2, height=1, sample_group=4, reconstructed_guides=True, shared_filter=False,
                     adaptive=dict(filter="inverse_cdf", detail="oidn", estimator="cycles_half", tile=1,
                                   pilot=12, frames=[frame] * 3, target=goal))
        check_sampling(trace, 12, self.adaptive)
        for key in ("filter_isolated", "primary_match", "variance_filter", "guide_contrast", "optical_reconstruction"):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "uniform adaptive"):
                check_sampling(dict(trace, **{key:True}), 12, self.adaptive)
        trace["adaptive"]["target"] = .17
        with self.assertRaisesRegex(ValueError, "uniform adaptive"):
            check_sampling(trace, 12, self.adaptive)
