"""The film contract is independent of the exporter and the measured result."""
import math
import unittest
from unittest.mock import patch

from paired_instance import check_sampling
from release_policy import camera_plan, camera_precision


class CameraPrecision(unittest.TestCase):
    def setUp(self):
        self.film = dict(res=[320, 96], layers=[["Combined", True, 0]])
        self.adaptive = dict(use_adaptive_sampling=True, adaptive_threshold=.01)

    def test_inactive_fields_do_not_change_fixed_request(self):
        for controls in ({}, dict(use_adaptive_sampling=False, adaptive_threshold=.01, samples=4096)):
            self.assertEqual(camera_precision(controls), (48, .17))
            self.assertEqual(camera_plan(dict(self.film, **controls)), (48, True))

    def test_precision_uses_only_relative_request(self):
        goal = .17 / 6
        self.assertEqual(camera_precision(self.adaptive), (144, goal))
        extra = dict(self.film, backend="any", seed=47, scene="abc", id="xyz",
                     noise_pct=100, detail=False, renderer="test", box=[0, 1, 2, 3])
        for n in (1, 32, 256, 4096):
            controls = dict(extra, samples=n, **self.adaptive)
            self.assertEqual(camera_precision(controls), (144, goal))
            self.assertEqual(camera_plan(controls), (144, True))
        for value, expected in ((0, goal), (.05, goal), (.1, .05), (.8, .17)):
            self.assertEqual(camera_precision(dict(self.adaptive, adaptive_threshold=value)),
                             (144, expected))

    def test_bounds_and_monotone_error(self):
        prev = 0
        for i in range(101):
            cap, goal = camera_precision(dict(self.adaptive, adaptive_threshold=i / 100))
            self.assertTrue(cap == 144 and cap % 4 == 0)
            self.assertTrue(prev <= goal <= .17)
            prev = goal

    def test_invalid_request_is_not_an_implicit_default(self):
        for k, cases in (("adaptive_threshold", (False, -1, 1.1, math.inf, math.nan, "0.05", None)),
                         ("use_adaptive_sampling", (0, 1, "True", None))):
            for value in cases:
                with self.subTest(k=k, value=value), self.assertRaises(ValueError):
                    camera_precision(dict(self.adaptive, **{k: value}))

    @patch.dict("os.environ", NB_INSTANCED_DETAIL="0")
    def test_receipt_rejects_base_target_and_supports_layer_override(self):
        _, goal = camera_precision(self.adaptive)
        counts = [0] * 13
        counts[4] = counts[12] = 1
        frame = dict(min=4, max=12, mean=8, histogram=counts)
        trace = dict(width=2, height=1, sample_group=4, reconstructed_guides=True, shared_filter=False,
                     adaptive=dict(filter="inverse_cdf", detail="sample_confidence", tile=8,
                                   pilot=4, frames=[frame] * 3, target=goal))
        check_sampling(trace, 12, self.adaptive)
        trace["adaptive"]["target"] = .17
        with self.assertRaisesRegex(ValueError, "uniform adaptive"):
            check_sampling(trace, 12, self.adaptive)
