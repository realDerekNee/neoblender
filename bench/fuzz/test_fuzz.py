import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from paired import AUDIT, SEEDS, PROFILE, prepare, collect, np
from scenes import frames, generate, UNITS, NODES
from reduce import variants, simplify, signature


class GeneratorTests(unittest.TestCase):
    def test_coverage(self):
        cases = [generate(i) for i in range(512)]
        self.assertEqual(cases,[generate(i) for i in range(512)])
        self.assertEqual(set(UNITS), {v["units"] for v in cases})
        self.assertEqual(set(NODES), {v["objects"]["hero"]["node"] for v in cases if "hero" in v["objects"]})
        self.assertTrue(any(v.get("travel") for v in cases))
        self.assertTrue(any(v["world"].get("fog_density") for v in cases))
        self.assertTrue(any(v["world"].get("pattern") for v in cases))
        self.assertTrue(any(v["camera"].get("dof_fstop") for v in cases))
        for v in cases:
            for obj in v["objects"].values():
                if obj.get("node") == "mix":
                    a,b = np.array(obj["colors"])
                    t = obj["weight"]
                    np.testing.assert_allclose(obj["material"]["base_color"], a*(1-t)+b*t)
                if obj.get("node") == "sss":
                    self.assertEqual(obj["material"]["alpha"], 1.)

    def test_shutter(self):
        v = generate(1)
        v.update(travel=1, spp=64)
        taps = list(frames(v, SEEDS[0], AUDIT))
        self.assertEqual(len(taps), 4)
        self.assertEqual(sum(x["spp"] for x in taps), v["spp"])
        self.assertEqual(len({x["seed"] for x in taps}), 4)
        for key in ("position", "target"):
            np.testing.assert_allclose(np.mean([x["camera"][key] for x in taps],axis=0),v["camera"][key])

    def test_nonmonotone_reduction(self):
        v = generate(5)
        pre = copy.deepcopy(v)
        options = list(variants(v, 6))
        self.assertTrue(all(full for _, _, full in options))
        self.assertEqual(v,pre)
        self.assertIn(simplify(v, [("object", "prop"), ("light", "L1")]), [o[0] for o in options])
        self.assertFalse(next(variants(v, 2))[2])

    def test_half_noise_guard(self):
        row = dict(passed=True, spatial_passed=False, neo_half_error_pct=5.,
                   cycles_half_error_pct=5., nrmse_pct=8.)
        self.assertIsNone(signature(row))
        self.assertEqual(signature(dict(row, nrmse_pct=55.)), "spatial")


class AuditTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=AUDIT)
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)/"case"
        self.dest = self.out/"trial"
        self.recipes = json.loads(json.dumps(dict(scene=dict(generate(1),w=8,h=8,spp=64,travel=1.))))
        self.plan = prepare(self.out,self.recipes)
        self.dest.mkdir()
        actual, records = {}, []
        for k,c in self.plan["cases"].items():
            actual[k] = dict(settings=dict(PROFILE,seed=c["seed"],samples=c["spp"]),device="CPU",blender="5.2")
            records.append(dict(name=k,seed=c["seed"],spp=c["spp"],device="metal",denoiser="none"))
            for folder in (self.out,self.dest):
                np.ones((8,8,3), "<f4").tofile(folder/(k+".f32"))
        (self.out/"actual.json").write_text(json.dumps(actual))
        (self.dest/"run.log").touch()
        (self.dest/"data.jsonl").write_text("\n".join(map(json.dumps,records)))
        (self.dest/"source.json").write_text(json.dumps(dict(device="metal")))

    def test_replay(self):
        row=collect(self.out,self.recipes,"trial")["scene"]
        self.assertTrue(row["passed"] and row["spatial_passed"])
        self.assertEqual(row["spp_per_seed"],64)

    def test_nonfinite(self):
        np.full((8,8,3),np.nan,"<f4").tofile(next(self.dest.glob("*.f32")))
        with self.assertRaises(ValueError):
            collect(self.out,self.recipes,"trial")

    def test_detect_changed_settings(self):
        actual = json.loads((self.out/"actual.json").read_text())
        next(iter(actual.values()))["settings"]["max_bounces"] = 4
        (self.out/"actual.json").write_text(json.dumps(actual))
        with self.assertRaises(ValueError):
            collect(self.out,self.recipes,"trial")

    def test_detect_input_mutation(self):
        self.recipes["scene"]["camera"]["lens_mm"] += 1.
        with self.assertRaises(ValueError):
            collect(self.out,self.recipes,"trial")

    def test_detect_missing_seed(self):
        p=self.dest/"data.jsonl"
        p.write_text("\n".join(p.read_text().splitlines()[:-1]))
        with self.assertRaises(ValueError):
            collect(self.out,self.recipes,"trial")


if __name__ == "__main__":
    unittest.main()
