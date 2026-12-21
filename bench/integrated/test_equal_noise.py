import copy
import unittest
import numpy as np
import equal_noise as e


class EqualNoise(unittest.TestCase):
    def setUp(self):
        self.x = np.full((3, 2, 3), 1.)
        self.y = self.x + np.array([[[-.05], [.05]]])
        self.c = e.score(self.y, self.x)

    def test_noise_is_relative_to_actual_control(self):
        self.assertTrue(e.passes(self.c, self.c))
        n = e.score(self.y + (self.y - self.x) * .1, self.x)
        self.assertLess(n["nrmse_pct"], 6)
        self.assertFalse(e.passes(n, self.c))

    def test_bias_is_separate(self):
        n = e.score(self.x + .01, self.x)
        self.assertAlmostEqual(n["noise_pct"], 0)
        self.assertAlmostEqual(n["bias_pct"], 1)
        for image in (self.x * 2, self.x * .97, self.x + [.04, -.04, 0]):
            r = e.score(image, self.x)
            self.assertFalse(e.passes(r, self.c))
            self.assertFalse(e.passes(self.c, r))

    def test_invalid_inputs(self):
        for image in (self.x * np.nan, self.x[..., 0], self.x[:1], np.zeros_like(self.x)):
            with self.assertRaises(ValueError):
                e.score(self.x, image)

    def test_missing_or_contradictory_evidence(self):
        for k in ("noise_pct", "bias_pct", "rgb_pct", "worst_pct"):
            m = dict(self.c)
            del m[k]
            self.assertFalse(e.passes(m, self.c))
        self.assertFalse(e.passes(dict(self.c, rgb_pct=[100., 0., 0.]), self.c))
        self.assertFalse(e.passes(dict(self.c, noise_pct=float("inf")), self.c))

    def test_recipe_integrity(self):
        c = dict(clean=True, head="7", scene="s", owner="33", reference="digest", tag="cycles",
                 cap=32, seed=0, row=dict(warm_ms=10.), linear=self.c)
        seeds = (365, 2027, 7919)
        native = [dict(c, tag="auto", cap=80, seed=s, row=dict(warm_ms=t)) for s, t in zip(seeds, (12, 10, 11))]
        self.assertEqual(e.time_of(native, seeds, c), 11)
        self.assertIsNone(e.time_of(native[:-1], seeds, c))
        for k, value in dict(head="8", owner="12", reference="other", tag="diag-raw", cap=81, seed=365, clean=False).items():
            a = copy.deepcopy(native)
            a[1][k] = value
            self.assertIsNone(e.time_of(a, seeds, c))

    def test_no_editing_receipts_in_linear_or_suite_results(self):
        c = dict(clean=True, head="7", scene="s", owner="33", reference="digest", tag="cycles",
                 cap=32, seed=0, row=dict(warm_ms=10.), linear=self.c)
        neo = dict(c, tag="auto", cap=80, seed=7, flags={"NB_STILL_EXACT_GUIDES": 0}, guide_hits=0)
        self.assertEqual(e.time_of([neo], [7], c), 10.)
        for bad in (dict(flags={"NB_STILL_EXACT_GUIDES": 1}), dict(flags={"HB_STILL_EXACT_GUIDES": "1"}),
                    dict(flags=None), dict(guide_hits=1)):
            self.assertIsNone(e.time_of([{**neo, **bad}], [7], c))
            self.assertIsNone(e.time_of([dict(neo, row={**neo["row"], **bad})], [7], c))
        rows = [dict(scene=k, head="h", machine="m", blender="b", certified=True, physical=True,
                     temporal=True, detail_200pct=True, cycles_ms=2., neo_ms=1.) for k in e.SUITE]
        rows[0]["guide_hits"] = 1
        self.assertIsNone(e.summarize(rows))

    def test_no_partial_leaderboard(self):
        rows = [dict(scene=k, head="h", machine="m", blender="b", certified=True, physical=True,
                     temporal=True, detail_200pct=True, cycles_ms=2., neo_ms=1.) for k in e.SUITE]
        rows[4]["neo_ms"] = 4.
        self.assertEqual(e.summarize(rows)["worst"], .5)
        self.assertAlmostEqual(e.summarize(rows)["geomean"], 2/4**.1)
        self.assertIsNone(e.summarize(rows[:-1]))
        for k,v in (("machine","other"),("head","other"),("blender","other"),("physical",False),
                    ("certified",False),("temporal",False),("neo_ms",0),("cycles_ms",float("nan"))):
            x = copy.deepcopy(rows)
            x[e.SUITE.index("film")][k] = v
            self.assertIsNone(e.summarize(x))

    def test_perfume_needs_positive_visual_review(self):
        rows = [dict(scene=k, head="h", machine="m", blender="b", certified=True,
                     physical=True, temporal=True, cycles_ms=2., neo_ms=1.) for k in e.SUITE]
        self.assertIsNone(e.summarize(rows))
        for value in (False, None, 1, "verified"):
            rows[e.SUITE.index("perfume_glass")]["detail_200pct"] = value
            self.assertIsNone(e.summarize(rows))

    def test_missing_receipt_fields_or_boolean_times_do_not_score(self):
        c = dict(clean=True, head="a", scene="s", owner="p", reference="a", tag="cycles",
                 cap=32, seed=0, row=dict(warm_ms=1.0), linear=self.c)
        n = dict(c, tag="auto", seed=42)
        for k in c:
            missing = {key: value for key, value in n.items() if key != k}
            self.assertIsNone(e.time_of([missing], [42], c), k)
        for value in (None, True, False, 0, -2, float("nan"), float("inf")):
            self.assertIsNone(e.time_of([dict(n, row={"warm_ms": value})], [42], c))
            self.assertIsNone(e.time_of([n], [42], dict(c, row={"warm_ms": value})))

    def test_real_scene_exact_limits_and_noise_identity(self):
        border = dict(self.c, rgb_pct=[-3., 1., 2.], bias_pct=-2., worst_pct=3.)
        self.assertTrue(e.passes(border, border))
        for field, value in (("bias_pct", -2.0001), ("worst_pct", 3.0001), ("noise_pct", False)):
            self.assertFalse(e.passes(dict(border, **{field: value}), border))
        image = self.y + np.array([.003, -.007, .002])
        q = e.score(image, self.x)
        self.assertAlmostEqual(q["noise_pct"], self.c["noise_pct"])
        self.assertGreater(q["nrmse_pct"], self.c["nrmse_pct"])
