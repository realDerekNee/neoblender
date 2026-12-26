import copy
import os
from unittest.mock import patch
import unittest
from pathlib import Path
from types import SimpleNamespace


from paired_instance import CONTROLS, check_pair, run


class PairedFrameTests(unittest.TestCase):
    def test_uniform_policy_rejects_override_before_loading_any_results(self):
        for override in (dict(spp=16), dict(metal_guides=True), dict(metal_oidn=True)):
            flags = dict(action="pair", uniform=True, blend=Path(__file__), work=Path("."),
                         spp=None, metal_guides=False, metal_oidn=False)
            with self.subTest(override=override), self.assertRaisesRegex(ValueError, "cannot be overridden"):
                run(SimpleNamespace(**(flags | override)))

    def setUp(self):
        view = dict(camera="Cam", frame=7, view="Standard", look="None", exposure=0, gamma=1)
        cfg = dict(version="abc", configured=["GPU", "AUTO"], project_device=["GPU", "AUTO"])
        transport = dict(**view, pixel_filter_type="GAUSSIAN", res=[320, 180],
                         compositor=True, layers=[["main", True, 0], ["edge", True, 70], ["off", False, 0]])
        for i, key in enumerate(k for group in CONTROLS for k in group):
            transport[key] = i
        self.control = dict(**cfg, transport=transport, rows=[dict(ms=[50, 6, 8], seed=7, spp=32)])
        trace = dict(metal_rt=True, seed=7, width=320, height=180, pixel_filter="GAUSSIAN",
                     effective_controls=[[transport[k] for k in row] for row in CONTROLS],
                     trace_ms=[8, 3, 1])
        self.post = dict(**view, **cfg, rows=[dict(ms=x) for x in (30, 8, 4)], layer_mode="USE",
                         layer_samples={"main": 12, "edge": 70}, layer_passes={"main": [0, 2], "edge": [0]},
                         layer_traces={"main": dict(trace, spp=12), "edge": dict(trace, spp=70)})

    def test_uses_complete_clocks_and_saved_layer_budgets(self):
        self.assertEqual(check_pair(self.control, self.post, 12, 7), (6, 7))
        self.post["layer_mode"] = "BOUNDED"
        with self.assertRaises(ValueError):
            check_pair(self.control, self.post, 12, 7)
        self.post["layer_samples"]["edge"] = self.post["layer_traces"]["edge"]["spp"] = 12
        self.assertEqual(check_pair(self.control, self.post, 12, 7), (6, 7))

    def test_cannot_drop_an_enabled_layer(self):
        for key in ("layer_passes", "layer_samples", "layer_traces"):
            post = copy.deepcopy(self.post)
            del post[key]["edge"]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "coverage"):
                check_pair(self.control, post, 12, 7)

    def test_guides_and_clocks_checked_for_every_trace(self):
        for trace in self.post["layer_traces"].values():
            trace.update(denoiser="metal_oidn", denoise_ms=[1, 1, 1], denoise_guides=True)
        self.assertEqual(check_pair(self.control, self.post, 12, 7, True, True), (6, 7))
        for k, v in (("denoise_guides", False), ("denoise_ms", [1, 1]),
                     ("trace_ms", [2, 1, float("nan")]), ("spp", 12), ("seed", 11)):
            post = copy.deepcopy(self.post)
            post["layer_traces"]["edge"][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                check_pair(self.control, post, 12, 7, True, True)

    def test_uniform_rejects_an_internally_consistent_manual_budget(self):
        self.post["layer_samples"]["main"] = 16
        self.post["layer_traces"]["main"]["spp"] = 16
        for trace in self.post["layer_traces"].values():
            trace.update(denoiser="metal_oidn", denoise_ms=[2, 2, 2], denoise_guides=True, noisy_guides=True)
        self.assertEqual(check_pair(self.control, self.post, 16, 7, True, True), (6, 7))
        with self.assertRaisesRegex(ValueError, "uniform camera plan"):
            check_pair(self.control, self.post, 16, 7, True, True, True)

    @patch.dict(os.environ, NB_INSTANCED_DETAIL="0")
    def test_uniform_requires_the_same_prefilter_mode_on_every_layer(self):
        self.control["transport"].update(use_adaptive_sampling=True, adaptive_threshold=.01)
        self.post["layer_samples"]["main"] = self.post["layer_traces"]["main"]["spp"] = 32
        for t in self.post["layer_traces"].values():
            counts = [0] * (t["spp"] + 1)
            n = t["spp"]
            counts[n] = 320 * 180
            receipt = dict(min=n, max=n, mean=n, histogram=counts, cap=n, minimum=64, step=16, pilot=n, target=.01, exposure=1.)
            t.update(denoiser="metal_oidn", denoise_ms=[5, 2, 2], denoise_guides=True, noisy_guides=False, guide_prefilter="accurate", guide_normal="camera_forward_z",
                     sample_group=2, shared_filter=False, reconstructed_guides=True,
                     adaptive=dict(filter="inverse_cdf", detail="oidn",
                     target=.01, estimator="cycles_half", tile=1, pilot=n, frames=[receipt] * 3))
        self.assertEqual(check_pair(self.control, self.post, 32, 7, True, True, True), (6, 7))
        candidate = copy.deepcopy(self.post)
        for t in candidate["layer_traces"].values():
            t["adaptive"]["detail"] = "measured_edges"
        with self.assertRaisesRegex(ValueError, "uniform adaptive"):
            check_pair(self.control, candidate, 32, 7, True, True, True)
        with patch.dict(os.environ, NB_INSTANCED_DETAIL="1"):
            self.assertEqual(check_pair(self.control, candidate, 32, 7, True, True, True), (6, 7))
            candidate["layer_traces"]["edge"]["adaptive"]["detail"] = "oidn"
            with self.assertRaisesRegex(ValueError, "uniform adaptive"):
                check_pair(self.control, candidate, 32, 7, True, True, True)
        with patch.dict(os.environ, NB_INSTANCED_DETAIL="unknown"), self.assertRaisesRegex(ValueError, "detail policy"):
            check_pair(self.control, self.post, 32, 7, True, True, True)
        for attr, value in (("shared_filter", True), ("reconstructed_guides", False)):
            bad = copy.deepcopy(self.post)
            bad["layer_traces"]["edge"][attr] = value
            with self.assertRaisesRegex(ValueError, "uniform adaptive"):
                check_pair(self.control, bad, 32, 7, True, True, True)
        for key in ("target", "pilot", "frames", "filter", "detail"):
            bad = copy.deepcopy(self.post)
            bad["layer_traces"]["edge"]["adaptive"].pop(key)
            with self.assertRaisesRegex(ValueError, "uniform adaptive"):
                check_pair(self.control, bad, 32, 7, True, True, True)
        bad = copy.deepcopy(self.post)
        bad["layer_traces"]["main"]["adaptive"]["frames"][2]["histogram"][32] -= 1
        with self.assertRaisesRegex(ValueError, "adaptive camera receipt"):
            check_pair(self.control, bad, 32, 7, True, True, True)
        for field, wrong in (("guide_prefilter", "none"), ("guide_normal", "backward_z"), ("noisy_guides", True)):
            bad = copy.deepcopy(self.post)
            bad["layer_traces"]["edge"][field] = wrong
            with self.assertRaisesRegex(ValueError, "missing uniform"):
                check_pair(self.control, bad, 32, 7, True, True, True)
        self.post["layer_traces"]["edge"].pop("noisy_guides")
        with self.assertRaisesRegex(ValueError, "missing uniform"):
            check_pair(self.control, self.post, 32, 7, True, True, True)

    def test_check_plain_single_layer_and_control(self):
        self.control["transport"].update(compositor=False, layers=[["main", True, 0]])
        self.post["trace"] = self.post.pop("layer_traces")["main"]
        self.assertEqual(check_pair(self.control, self.post, 12, 7), (6, 7))
        for k, v in (("ms", [10, 7]), ("seed", 8), ("spp", 1)):
            control = copy.deepcopy(self.control)
            control["rows"][0][k] = v
            with self.subTest(key=k), self.assertRaises(ValueError):
                check_pair(control, self.post, 12, 7)
