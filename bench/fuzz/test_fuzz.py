import copy
import json
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from paired import AUDIT, SEEDS, PROFILE, prepare, collect, np, render_batch
from scenes import frames, generate, UNITS, NODES
from reduce import variants, simplify, signature
from fixtures_fuzz import check_regressions, regression_cases
from recheck import controls
from summarize import metrics
from retest import selection
from extend import partition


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

    def test_minimal_controls(self):
        controls_by_name=regression_cases()
        self.assertEqual(len(controls_by_name),13)
        self.assertLess(controls_by_name["subpixel"]["lights"][0]["kind"]["size"][0],
                        controls_by_name["pin"]["lights"][0]["kind"]["size"][0])
        self.assertEqual(controls()["alloy"]["objects"]["hero"]["material"]["roughness"],.94)
        for unit in ("meters","millimeters"):
            v=controls_by_name["mist_"+unit]
            self.assertAlmostEqual(v["world"]["fog_density"]/v["metres"],.0005)
        ok=dict(passed=True,spatial_passed=True)
        check_regressions(dict(case=ok),["case"])
        for bad in (dict(ok,spatial_passed=False),dict(ok,passed=False)):
            with self.assertRaises(ValueError):
                check_regressions(dict(case=bad),["case"])
        with self.assertRaises(ValueError):
            check_regressions({},["case"])

    def test_shutter(self):
        v = generate(1)
        v.update(travel=1, spp=64)
        taps = list(frames(v, SEEDS[0], AUDIT))
        self.assertEqual(len(taps), 4)
        self.assertEqual(sum(x["spp"] for x in taps), v["spp"])
        self.assertEqual(len({x["seed"] for x in taps}), 4)
        for key in ("position", "target"):
            np.testing.assert_allclose(np.mean([x["camera"][key] for x in taps],axis=0),v["camera"][key])

    def test_motion_reduction_and_immutable_lens(self):
        v = dict(generate(1), travel=.3, spp=64)
        v["camera"].update(dof_fstop=1.4, dof_focus_dist=1.)
        off = simplify(v, [("camera", "motion")])
        self.assertEqual(len(list(frames(off, SEEDS[0], AUDIT))), 1)
        self.assertEqual(off["camera"], v["camera"])
        self.assertNotIn("travel", off)
        off = simplify(v, [("camera", "dof")])
        self.assertEqual(len(list(frames(off, SEEDS[0], AUDIT))), 4)
        self.assertNotIn("dof_fstop", off["camera"])
        self.assertIn("dof_fstop", v["camera"])

    def test_round_two_interface_population(self):
        from interfaces import cases
        d = cases()
        self.assertEqual(len(d), 44)
        self.assertEqual(len([k for k in d if k.startswith("front")]), 18)
        self.assertEqual(d, cases())
        self.assertEqual(d["smooth_glass"]["objects"]["hero"]["material"]["roughness"], 0.)
        self.assertEqual(d["coat_100_24"]["objects"]["hero"]["material"]["clearcoat"], 1.)
        from cohort import group
        row = dict(passed=False, spatial_passed=False, delta_pct=3., nrmse_pct=7.,
                   neo_half_error_pct=1., cycles_half_error_pct=5.)
        self.assertEqual(group(row), "resample")
        self.assertEqual(group(dict(row, nrmse_pct=12.)), "strong")
        self.assertEqual(group(dict(row, invalid="black", neo=0., cycles=0.)), "black-both")
        self.assertEqual(group(dict(row, invalid="black", neo=1., cycles=0.)), "black-one")

    def test_confirm_losses_and_strong_on_either_side(self):
        from retest2 import selection
        ok = dict(passed=True, spatial_passed=True)
        strong = dict(passed=False, spatial_passed=False, nrmse_pct=23., delta_pct=-3.,
                      neo_half_error_pct=.5, cycles_half_error_pct=1.)
        uncertain = dict(strong, cycles_half_error_pct=18.)
        self.assertEqual(selection(ok, uncertain), "lost")
        self.assertEqual(selection(ok, strong), "lost")
        self.assertEqual(selection(strong, ok), "strong")
        self.assertEqual(selection(uncertain, strong), "strong")
        self.assertIsNone(selection(uncertain, uncertain))
        self.assertEqual(selection(ok, dict(strong, invalid="black", neo=0., cycles=1.)), "one-black")
        self.assertIsNone(selection(uncertain, dict(strong, invalid="black", neo=0., cycles=0.)))

    def test_flux_quadrature(self):
        from flux import recipes, integral, IOR, N
        controls = recipes()
        self.assertEqual(len(controls), 2*N)
        for j in range(N):
            a, b = (controls[f"{s}_{j}"] for s in ("enter", "exit"))
            faces = a["objects"]["hero"]["faces"]
            faces[:] = [f[::-1] for f in faces]
            self.assertEqual(a, b)
        # With no energy restoration, Smith transmission integrated over the
        # two projected hemispheres should differ by the squared IOR.
        avg = []
        for eta in (IOR, 1./IOR):
            rows = [integral(((i+.5)/N)**.5, eta, n=96) for i in range(N)]
            self.assertTrue(all(r > 0 and t > 0 and r+t <= 1.01 for r,t in rows))
            avg.append(sum(t for _,t in rows)/N)
        self.assertLess(abs(avg[0]/avg[1] - IOR**2), .025)

    def test_glass_counterfactuals_only_change_one_variable(self):
        from glass_paths import variants, SELECTED
        from interfaces import cases
        inputs = {f"r{i}": generate(i, 7124803, "studio") for i in SELECTED}
        original = copy.deepcopy(inputs)
        group = variants(inputs)
        self.assertEqual(inputs, original)
        self.assertEqual(len(group), 48)
        sample = cases()["front_150_94_71"]
        faces = sample["objects"]["hero"]["faces"]
        faces[:] = [f[::-1] for f in faces]
        self.assertEqual(group["exit_front_150_94_71"], sample)
        for k in inputs:
            closed = group["closed_"+k]
            opened = group["open_"+k]
            control = group["control_"+k]
            original_faces = closed["objects"]["hero"]["faces"]
            faces = opened["objects"]["hero"]["faces"]
            self.assertLess(len(faces), len(original_faces))
            self.assertTrue(all(face in original_faces for face in faces))
            faces[:] = original_faces
            self.assertEqual(opened, closed)
            self.assertEqual(control["objects"]["hero"]["material"]["roughness"], .24)
            control["objects"]["hero"]["material"]["roughness"] = closed["objects"]["hero"]["material"]["roughness"]
            self.assertEqual(control, closed)

    def test_closeup_conserves_scene_dimensions(self):
        from closeup import units
        raw = next(v for v in (generate(i) for i in range(512))
                   if "fog_density" in v["world"] and "hero" in v["objects"]
                   and v["lights"][0]["kind"]["type"] != "sun")
        original = copy.deepcopy(raw)
        for unit in UNITS:
            v = units(units(raw, unit), raw["units"])
            self.assertEqual(v["units"], raw["units"])
            np.testing.assert_allclose(v["objects"]["hero"]["vertices"], raw["objects"]["hero"]["vertices"])
            np.testing.assert_allclose(v["camera"]["position"], raw["camera"]["position"])
            self.assertAlmostEqual(v["lights"][0]["energy"], raw["lights"][0]["energy"])
            self.assertAlmostEqual(v["world"]["fog_density"], raw["world"]["fog_density"])
        self.assertEqual(raw, original)

    def test_nonmonotone_reduction(self):
        v = generate(5)
        pre = copy.deepcopy(v)
        options = list(variants(v, 6))
        self.assertTrue(all(full for _, _, full in options))
        self.assertEqual(v,pre)
        self.assertIn(simplify(v, [("object", "prop"), ("light", "L1")]), [o[0] for o in options])
        self.assertFalse(next(variants(v, 2))[2])

    def test_partition_is_exhaustive_and_disjoint(self):
        a,b=partition(4608,128,61743,16,64)
        self.assertTrue(a and b)
        self.assertEqual(set(a) & set(b),set())
        self.assertEqual(set(a) | set(b),{f"r{i}" for i in range(4608,4736)})
        for k,v in {**a,**b}.items():
            self.assertEqual(k in b,v["objects"].get("hero",{}).get("node")=="sss")
            self.assertEqual(v,dict(generate(v["index"]),w=16,h=16,spp=64,map_resolution=64))

    def test_retest_policy(self):
        a=dict(passed=True, spatial_passed=True)
        b=dict(passed=True, spatial_passed=False, neo_half_error_pct=5.,
               cycles_half_error_pct=5., nrmse_pct=7.)
        self.assertEqual(selection(a,b),"lost-pass")
        self.assertEqual(selection(a,dict(a,invalid="black")), "lost-pass")
        self.assertIsNone(selection(b,b))
        self.assertEqual(selection(b,dict(b,nrmse_pct=18.)),"strong-residual")
        self.assertIsNone(selection(a,a))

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

    def test_scoring_is_read_only_in_replay(self):
        original=b"preserved"
        path=self.dest/"scores.json"
        path.write_bytes(original)
        collect(self.out,self.recipes,"trial",save=False)
        self.assertEqual(path.read_bytes(),original)

    def test_frozen_hdr_paths_are_portable_only_when_explicit(self):
        old=self.out
        self.recipes["scene"]["world"].update(pattern="stripe",hdri_rotation_deg=10.)
        self.out=old.parent/"frozen"
        plan=prepare(self.out,self.recipes)
        for file in old.glob("*.f32"):
            file.rename(self.out/file.name)
        (old/"actual.json").rename(self.out/"actual.json")
        self.dest.rename(self.out/"trial")
        moved=self.out.rename(old.parent/"moved")
        with self.assertRaisesRegex(ValueError,"settings mismatch"):
            collect(moved,self.recipes,"trial",save=False)
        rows=collect(moved,self.recipes,"trial",save=False,relocated=True)
        self.assertTrue(rows["scene"]["passed"])
        next(iter(plan["cases"].values()))["world"]["hdri_path"]="/not/the/same.hdr"
        (moved/"plan.json").write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError,"wrong HDR input"):
            collect(moved,self.recipes,"trial",save=False,relocated=True)

    def test_cross_worker_cooldown_and_release(self):
        import os
        import paired
        lock = self.out/"test.lock"
        (self.out/"released").write_text("90.")
        lock.write_text("other")
        calls = []
        def spawn(path, args, env):
            calls.append(args)
            if len(calls) == 2:
                lock.write_text(str(os.getpid()))
            return 11
        with (patch("paired.AUDIT", self.out), patch("paired.LOCK", lock), patch("builtins.print"),
              patch("paired.shutil.which", return_value="/usr/bin/shlock"),
              patch("paired.os.posix_spawn", side_effect=spawn),
              patch("paired.os.waitpid", side_effect=[(11, 256), (11, 0)]),
              patch("paired.time.time", return_value=100.),
              patch("paired.time.sleep") as sleep, patch("paired.quiet.wait_for_slot") as wait):
            with self.assertRaises(ArithmeticError):
                with paired.lease():
                    self.assertEqual(lock.read_text(), str(os.getpid()))
                    raise ArithmeticError
            self.assertEqual((self.out/"released").read_text(), "100.0")
            self.assertFalse(lock.exists())
            sleep.assert_called_once_with(20.5)
            wait.assert_called_once_with()
            self.assertEqual(calls[0], ["/usr/bin/shlock", "-f", str(lock), "-p", str(os.getpid())])

    def test_batch_holds_only_one_lease_and_releases_on_failure(self):
        seen=[]
        with patch("paired.lease") as lease:
            with self.assertRaises(ValueError):
                with render_batch() as jobs:
                    jobs.append(lambda:seen.append("first"))
                    jobs.append(lambda:int("failed"))
                    jobs.append(lambda:seen.append("last"))
                    lease.assert_not_called()
            self.assertEqual(seen,["first"])
            lease.assert_called_once_with()
            lease.return_value.__exit__.assert_called_once()

    def test_black_film_is_not_an_energy_pass(self):
        for path in self.dest.glob("*.f32"):
            np.zeros((8,8,3),"<f4").tofile(path)
        row=collect(self.out,self.recipes,"trial")["scene"]
        self.assertFalse(row["passed"] or row["spatial_passed"])
        self.assertEqual(metrics(row)["status"],"black")
        self.assertGreater(row["cycles"],0)

    def test_wrong_device(self):
        p=self.dest/"data.jsonl"
        p.write_text(p.read_text().replace("metal","cpu"))
        with self.assertRaises(ValueError):
            collect(self.out,self.recipes,"trial")

    def test_hdr_bytes(self):
        self.recipes["scene"]["world"].update(pattern="stripe",hdri_rotation_deg=10.)
        (self.out/"stripe.hdr").write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError,"HDR changed"):
            collect(self.out,self.recipes,"trial")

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
    AUDIT.mkdir(exist_ok=True)
    unittest.main()
