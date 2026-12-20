"""Checks of selection, pair validation and opt-in renderer flags, no GPU needed."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from paired import flags, partitions, prepare, settings, SEEDS
from product import selection
from resample import high_cases, split_cases
from review3 import decisions, closed_prefix
from scenes import generate, volume_case


class RoundThree(unittest.TestCase):
    def test_every_failure(self):
        # A one-sided black image remains a failed input. A double black
        # gets its own volume follow-up, never a pass.
        passed = dict(passed=True, spatial_passed=True)
        black = dict(passed=False, spatial_passed=False, invalid="black", neo=0., cycles=0.)
        valid = dict(neo_half_error_pct=1., cycles_half_error_pct=1., nrmse_pct=10.,
                     neo=1., cycles=1., passed=True, spatial_passed=False, delta_pct=0.)
        cases = [passed, black, dict(black, neo=1.), valid,
                 dict(valid, nrmse_pct=1., passed=False, spatial_passed=True,delta_pct=3.)]
        rows = {i: (dict(index=i, spp=64), row) for i,row in enumerate(cases)}
        self.assertEqual(high_cases(rows), {i:dict(index=i,spp=1024) for i in (2,3,4)})
        self.assertTrue(all(v["spp"]==64 for v,_ in rows.values()))

    def test_dark_retry(self):
        a = generate(0,20261220,"studio")
        dark = dict(passed=False, spatial_passed=False, invalid="black", neo=0., cycles=0.)
        hi, fog = split_cases({"r0": (a, dark), "r1": (dict(a,world={}),dark)})
        self.assertEqual(fog["r0"],dict(a,spp=1024,volume_bounces=1))
        self.assertEqual(hi,{"r1":dict(a,spp=1024,world={})})

    def test_no_cherry_picking(self):
        r = dict(passed=True, spatial_passed=True)
        a = dict(r, spatial_passed=False, neo=1., cycles=1., delta_pct=0., nrmse_pct=10.,
                 neo_half_error_pct=1.,cycles_half_error_pct=1.)
        scene = dict(generate(42,20261220,"studio"), spp=64)
        low = {"r42":(scene,a)}
        high = {"r42":(dict(scene,spp=1024),r)}
        self.assertEqual(list(decisions(low,high))[0]["final"],"pass")
        for other in ({}, {"r42":(scene,r)}, {"r42":(dict(scene,spp=1024,lights=[]),r)}):
            with self.assertRaises(ValueError):
                list(decisions(low,other))
        with self.assertRaises(ValueError):
            list(decisions({"r42":(scene,r)},high))

    def test_closed_prefix_is_contiguous(self):
        fail = dict(passed=False, spatial_passed=False, invalid="black", neo=0., cycles=0.)
        low={f"r{i}":(None,fail) for i in range(10)}
        high={k:v for k,v in low.items() if k not in ("r2","r7")}
        dark={"r2":low["r2"]}
        cases,done,volume=closed_prefix(low,high,dark,block=3)
        self.assertEqual(list(cases),[f"r{i}" for i in range(6)])
        self.assertEqual(set(done)|set(volume),set(cases))
        with self.assertRaises(ValueError):
            closed_prefix(low,high,dark,block=8)

    def test_no_profile_leak(self):
        self.assertEqual(flags("metal", "product", 0, False), {})
        with self.assertRaises(ValueError):
            flags("metal","product",0,True)
        self.assertEqual(flags("metal", "control", 0, False), dict(NB_PHYSICS_UNCLAMPED="1"))
        self.assertEqual(settings("physics", 0)["volume_bounces"], 0)
        self.assertEqual(settings("physics", 1)["volume_bounces"], 1)
        self.assertEqual(settings("product", 0)["sample_clamp_indirect"],10)
        self.assertEqual(settings("control", 0)["sample_clamp_indirect"],0)
        self.assertNotIn("NB_CYCLES_BSDF",flags("metal","physics",0,False))
        self.assertEqual(flags("metal","physics",0,True)["NB_CYCLES_BSDF"],"1")

    def test_blind_draw(self):
        rows = {f"r{i}":(dict(index=i),None) for i in range(12000)}
        draw = selection(rows)
        self.assertEqual(len(draw),1000)
        self.assertEqual(draw,selection(dict(reversed(list(rows.items())))))
        self.assertEqual(draw,selection({k:(v,"pass") for k,(v,r) in rows.items()}))

    def test_sun_and_finite_volume_are_distinct(self):
        v = generate(0,20261220,"studio")
        before = deepcopy(v)
        a, b = volume_case(v),volume_case(v,finite=True)
        self.assertEqual(v,before)
        self.assertEqual(a,dict(v,volume_bounces=1))
        self.assertEqual(b["lights"][:-1],a["lights"])
        self.assertAlmostEqual(b["lights"][-1]["energy"]*v["metres"]**2,36.)
        self.assertAlmostEqual(b["lights"][-1]["kind"]["position"][-1]*v["metres"],2.5)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                prepare(Path(tmp)/"bad",{"r0":a})
            job=prepare(Path(tmp)/"fog",{"r0":a},volume_bounces=1)
            self.assertEqual(job["cycles"]["volume_bounces"],1)

    def test_partitions_are_disjoint_and_keep_seed_pairs(self):
        v=generate(0,20261220,"studio")
        with tempfile.TemporaryDirectory() as tmp:
            job=prepare(Path(tmp)/"frames",{f"r{i}":dict(v,travel=.05,spp=64) for i in range(5)})
        parts=partitions(job,3)
        found=set()
        for p in parts:
            self.assertEqual(p["cycles"],job["cycles"])
            self.assertFalse(found & p["cases"].keys())
            for name,c in p["cases"].items():
                self.assertEqual(c,job["cases"][name])
                for seed in SEEDS:
                    self.assertIn(c["frame_id"]+"_"+str(seed),p["cases"])
            found.update(p["cases"])
        self.assertEqual(found,job["cases"].keys())


if __name__ == "__main__":
    unittest.main()
