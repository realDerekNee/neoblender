"""Prevent optimistic billing or acceptance of an unrelated compiler cache."""

import unittest

from native_score import trace_costs
from warm_motion import shader_keys


class NativeFilm(unittest.TestCase):
    def setUp(self):
        memory = {"footprint": 8 << 30, "compiler_inclusive_upper": 10 << 30}
        self.export = dict(seconds=3.0, open_ms=100.0, **memory)
        self.trace = dict(
            ms=[40, 37],
            handoff_ms=[4.0, 5.0],
            intervals=[[1.0, 1.25]],
            load_ms=500.0,
            metal=6 << 30,
            bvh_ms=250.0,
            **memory,
        )
        self.post = dict(rows=[{"ms": 34.0}, {"ms": 29.0}], prep_ms=79.0, **memory)

    def test_first_and_repeat_includes_conversion_io_and_original_compositor(self):
        row = trace_costs(self.export, self.trace, self.post)
        self.assertEqual(row["first_ms"], 3657)
        self.assertEqual(row["steady_ms"], 71)
        self.assertNotIn("speedup", row)

    def test_missing_post_or_compiler_memory_is_rejected(self):
        self.trace["compiler_inclusive_upper"] = 28 << 30
        with self.assertRaises(ValueError):
            trace_costs(self.export, self.trace, self.post)
        self.trace["compiler_inclusive_upper"] = 12 << 30
        self.post["rows"].pop()
        with self.assertRaises(ValueError):
            trace_costs(self.export, self.trace, self.post)

    def test_compare_all_three_pipeline_cache_entries(self):
        key = "FC" * 16
        log = "\n".join(
            f"PSO_GENERIC | {i} | integrator_shade_{stage} |   0.00s | load: Apple_M5_Max/integrator_shade_{stage}/PSO_GENERIC/{key}.bin"
            for i, stage in zip((11, 13, 15), ("surface", "volume", "shadow"))
        )
        self.assertEqual(shader_keys(log, "load"), key)
        for incomplete in (
            log.split("\n")[0],
            log.replace(key, "A" * 32, 1),
            log.replace("load:", "new:", 1),
        ):
            with self.assertRaises(ValueError):
                shader_keys(incomplete, "load")


class ProductionGate(unittest.TestCase):
    def test_crop_or_own_reference_must_not_be_ignored(self):
        from audit import SEEDS
        from native_gate import accept

        rows = [{"seed": s, "pass_common": True, "pass_own": True} for s in SEEDS]
        yes = {"passed": True}
        self.assertTrue(accept(rows, yes, True)["eligible"])
        self.assertFalse(accept(rows, yes, False)["eligible"])
        self.assertFalse(accept(rows, {"passed": False}, True)["eligible"])
        self.assertFalse(accept(rows[:2], yes, True)["eligible"])
        rows[1]["pass_own"] = False
        self.assertFalse(accept(rows, yes, True)["display"])
        rows[1].update(pass_common=False, pass_own=True)
        self.assertFalse(accept(rows, yes, True)["display"])

    def test_split_is_only_a_diagnostic(self):
        import numpy as np
        from native_gate import split_control

        one = np.ones((2, 2, 3))
        data = split_control([one * 1.13, one * 1.13], [one, one])
        self.assertAlmostEqual(data["residual_pct"], 13)
        self.assertNotIn("passed", data)
        data = split_control([one * 1.1, one * 0.9], [one, one])
        self.assertLess(data["signed_cross"], 0)
        self.assertAlmostEqual(data["native_noise_pct"], 10)
        with self.assertRaises(ValueError):
            split_control([one, one], [one, one * 0])


if __name__ == "__main__":
    unittest.main()
