import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from certify import check_repeat, error_stats, timed_job
from reference_ladder import validate_streams
from run import require_profile, require_scene_transport
from score import require_audit_pair, require_audit_parts


class IndependentFilms(unittest.TestCase):
    def test_no_unreported_audit_overrides(self):
        require_scene_transport({})
        require_scene_transport({"HB_PHYSICS_REFERENCE": "1", "NB_PHYSICS_REFERENCE": "0"})
        for key in ("PHYSICS_REFERENCE", "PHYSICS_UNCLAMPED"):
            for prefix in ("NB_", "HB_"):
                with self.assertRaisesRegex(ValueError, key):
                    require_scene_transport({prefix + key: "1"})

    def test_explicit_audit_transport(self):
        require_profile("audit", {"NB_PHYSICS_REFERENCE": "1"})
        for profile in ("scene", "physical", "no-glossy", "no-indirect"):
            with self.assertRaises(ValueError):
                require_profile(profile, {"NB_PHYSICS_REFERENCE": "1"})
        for env in ({}, {"HB_PHYSICS_REFERENCE": "1"}, {"NB_PHYSICS_UNCLAMPED": "1"}):
            with self.assertRaises(ValueError):
                require_profile("audit", env)

    def test_mixed_raw_reference_rejected(self):
        valid = dict(profile="audit", applied_profile="audit", source_controls=[5, 3, 1],
                     controls=[0, 0, 0], transport_depth=[12, 12], name="classroom",
                     tag="cycles_512r", height=1080, width=1920, parts=4, spp=32)
        parts = [valid | dict(part=i) for i in range(4)]
        require_audit_parts(valid, parts)
        for change in (dict(name="monster"), dict(part=3), dict(controls=[5, 0, 0]),
                       dict(transport_depth=[8, 8]), dict(profile="physical")):
            with self.assertRaises(ValueError):
                require_audit_parts(valid, [parts[0] | change, *parts[1:]])
        with self.assertRaises(ValueError):
            require_audit_parts(valid, parts[1:])

    def test_matching_audit_transport(self):
        valid = dict(profile="audit", applied_profile="audit", source_controls=[5, 3, 1],
                     controls=[0, 0, 0], transport_depth=[12, 12])
        require_audit_pair(valid, valid)
        for change in (dict(profile="physical", applied_profile="physical", controls=[5, 0, 0]),
                       dict(controls=[5, 0, 0]), dict(transport_depth=[12, 4]),
                       dict(transport_depth=None), dict(transport_depth=[8, 8]), dict(region=[1, 2])):
            for pair in ((valid, valid | change), (valid | change, valid)):
                with self.assertRaises(ValueError):
                    require_audit_pair(*pair)

    def setUp(self):
        rng = np.random.default_rng(31415)
        self.films = [rng.integers(-1, 2, (108, 191, 3)).astype("f") + 90 for _ in range(4)]
        self.timed = rng.integers(-4, 5, (108, 191, 3)).astype("f") + 90

    def test_repeat_and_stable_requirements_are_separate(self):
        a, b, x, y = self.films
        full = (x + y) * 0.5
        self.assertTrue(error_stats(a, b, full, x, y, self.timed)["passes"])
        biased = error_stats(a, b, full + 0.54, x + 0.54, y + 0.54, self.timed)
        self.assertTrue(biased["cross_pass"])
        self.assertFalse(biased["stable_pass"])
        self.assertFalse(biased["passes"])
        noisy = error_stats(a, b, full * 4, x, y, self.timed)
        self.assertFalse(noisy["cross_pass"])
        self.assertFalse(noisy["passes"])
        rough = error_stats(a * 4, b * 4, full * 4, x * 4, y * 4, self.timed)
        self.assertFalse(rough["reference_ready"])
        self.assertFalse(rough["passes"])

    def test_duplicate_nonfinite_and_edge(self):
        a, b, x, y = self.films
        for z in [a, b, x, y, x * np.nan, x[:80]]:
            with self.assertRaises(ValueError):
                error_stats(a, b, z, x, y, self.timed)
        x[:, -1] += 20
        y[:, -1] += 20
        self.assertFalse(error_stats(a, b, 0.5 * (x + y), x, y, self.timed)["stable_pass"])

    def test_own_cycles_floor_uses_matched_streams_and_budget(self):
        a, b, x, y = self.films
        full = (x + y) * 0.5
        # The wrong cross pairing adds a large negative covariance term.
        u, v = a + 1, b + 1
        stats = error_stats(a, b, full + 0.8, x, y, self.timed, prefixes=(u, v), repeat=x + 0.8)
        self.assertEqual(stats["stable_limit_rms"], 1)
        self.assertTrue(stats["passes"])
        self.assertGreater(stats["stable_rms"], 0.5)
        small = error_stats(
            a,
            b,
            full + 0.8,
            x,
            y,
            self.timed,
            prefixes=(a + 0.1, b + 0.1),
            repeat=x + 0.8,
        )
        self.assertEqual(small["stable_limit_rms"], 0.5)
        self.assertFalse(small["passes"])
        high = error_stats(a, b, full + 1.2, x, y, self.timed, prefixes=(u, v), repeat=y + 1.2)
        self.assertFalse(high["stable_pass"])
        for pair, other in [
            ((a, v), y + 0.8),
            ((u, v), full),
            ((v, v), y + 0.8),
            (None, y),
        ]:
            with self.assertRaises(ValueError):
                error_stats(a, b, full, x, y, self.timed, prefixes=pair, repeat=other)

    def test_repeat_uses_same_config_and_disjoint_seeds(self):
        job = {"name": "x", "spp": 16, "light_sampling": "auto", "seeds": [32, 33]}
        other = dict(job, seeds=[40, 41])
        check_repeat(job, other)
        for change in [
            {"name": "y"},
            {"spp": 32},
            {"light_sampling": "off"},
            {"seeds": [33, 34]},
        ]:
            with self.assertRaises(ValueError):
                check_repeat(job, dict(other, **change))

    def test_timed_quality_below_repeat_and_independent_of_reference_budget(self):
        a, b, x, y = self.films
        n = 90 + 2.5 * (x + y - 180)
        stats = error_stats(a, b, n, 90 + 5 * (x - 90), 90 + 5 * (y - 90), self.timed * 2 - 90)
        self.assertLess(stats["neo_to_a_db"], 40)
        self.assertGreater(stats["margin_a_db"], 0)
        self.assertGreater(stats["margin_b_db"], 0)
        self.assertTrue(stats["passes"])
        for duplicate in [a, b, x, y, n]:
            with self.assertRaises(ValueError):
                error_stats(a, b, n, x, y, duplicate)

    def test_timed_ledger(self):
        cy = dict(
            width=1920,
            height=1080,
            frame=1,
            exposure=0.0,
            controls=[0, 10, 1],
            source_controls=[0, 10, 1],
            blender="5.3.0",
            applied_profile="scene",
        )
        state = dict(name="test", settings=cy, batches=[dict(first=31000, chunks=16)])
        job = dict(
            cy,
            name="test",
            tag="cycles_128r",
            profile="scene",
            parts=2,
            chunks=4,
            ref=True,
            spp=32,
            ms=[1, 2, 3, 4],
            seeds=[8, 9, 10, 11],
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "cycles_128r.json"

            def submit(job, part_change=None):
                path.write_text(json.dumps(job))
                for k in range(2):
                    part = dict(
                        job,
                        part=k,
                        chunks=2,
                        seed=8 + k * 2,
                        seeds=job["seeds"][2 * k : 2 * k + 2],
                        ms=job["ms"][2 * k : 2 * k + 2],
                    )
                    if k == 1 and part_change:
                        part.update(part_change)
                    path.with_suffix(f".p{k}.json").write_text(json.dumps(part))
                return timed_job(path, "cycles", state)

            self.assertEqual(submit(job), job)
            for change in (
                dict(name="other"),
                dict(exposure=0.1),
                dict(frame=2),
                dict(controls=[0, 0, 1]),
                dict(seeds=list(range(31000, 31004))),
                dict(ms=[0, 2, 3, 4]),
                dict(ms=[1, 2, 3, float("inf")]),
            ):
                with self.assertRaises(ValueError):
                    submit(dict(job, **change))
            for change in (
                dict(ms=[3, 5]),
                dict(seed=9),
                dict(profile="physical"),
                dict(denoise=True),
            ):
                with self.assertRaises(ValueError):
                    submit(job, change)

    def test_checkpoint_independence(self):
        batches = [dict(first=31000 + i * 16, chunks=16, spp=32, ms=[1] * 16) for i in range(2)]
        s = dict(
            name="flat",
            spp=512,
            complete=False,
            batches=batches,
            history=[dict(spp=512, db=40)],
        )
        validate_streams(s)
        for key, value in (
            ("first", 31001),
            ("chunks", 15),
            ("spp", 16),
            ("ms", [1] * 15),
        ):
            bad = copy.deepcopy(s)
            bad["batches"][1][key] = value
            with self.assertRaises(ValueError):
                validate_streams(bad)
        for bad in [
            dict(s, complete=True),
            dict(s, spp=1024),
            dict(s, history=[dict(spp=512, db=41)]),
        ]:
            with self.assertRaises(ValueError):
                validate_streams(bad)
        validate_streams(dict(s, complete=True, history=[dict(spp=512, db=40.000001)]))
