import copy
import unittest

import numpy as np
from certify import error_stats
from reference_ladder import validate_streams
from run import require_scene_transport


class IndependentFilms(unittest.TestCase):
    def test_no_unreported_audit_overrides(self):
        require_scene_transport({})
        require_scene_transport({"HB_PHYSICS_REFERENCE": "1", "NB_PHYSICS_REFERENCE": "0"})
        for key in ("PHYSICS_REFERENCE", "PHYSICS_UNCLAMPED"):
            for prefix in ("NB_", "HB_"):
                with self.assertRaisesRegex(ValueError, key):
                    require_scene_transport({prefix + key: "1"})

    def setUp(self):
        rng = np.random.default_rng(31415)
        self.films = [rng.integers(-1, 2, (108, 191, 3)).astype("f") + 90 for _ in range(4)]

    def test_repeat_and_stable_requirements_are_separate(self):
        a, b, x, y = self.films
        full = (x + y) * 0.5
        self.assertTrue(error_stats(a, b, full, x, y)["passes"])
        biased = error_stats(a, b, full + 0.54, x + 0.54, y + 0.54)
        self.assertTrue(biased["cross_pass"])
        self.assertFalse(biased["stable_pass"])
        self.assertFalse(biased["passes"])
        noisy = error_stats(a, b, full * 4, x, y)
        self.assertFalse(noisy["cross_pass"])
        self.assertFalse(noisy["passes"])
        rough = error_stats(a * 4, b * 4, full * 4, x * 4, y * 4)
        self.assertFalse(rough["reference_ready"])
        self.assertFalse(rough["passes"])

    def test_duplicate_nonfinite_and_edge(self):
        a, b, x, y = self.films
        for z in [a, b, x, y, x * np.nan, x[:80]]:
            with self.assertRaises(ValueError):
                error_stats(a, b, z, x, y)
        x[:, -1] += 20
        y[:, -1] += 20
        self.assertFalse(error_stats(a, b, 0.5 * (x + y), x, y)["stable_pass"])

    def test_checkpoint_independence(self):
        batches = [dict(first=31000 + i * 16, chunks=16, spp=32, ms=[1] * 16) for i in range(2)]
        s = dict(name="flat", spp=512, complete=False, batches=batches, history=[dict(spp=512, db=40)])
        validate_streams(s)
        for key, value in (("first", 31001), ("chunks", 15), ("spp", 16), ("ms", [1] * 15)):
            bad = copy.deepcopy(s)
            bad["batches"][1][key] = value
            with self.assertRaises(ValueError):
                validate_streams(bad)
        for bad in [dict(s, complete=True), dict(s, spp=1024), dict(s, history=[dict(spp=512, db=41)])]:
            with self.assertRaises(ValueError):
                validate_streams(bad)
        validate_streams(dict(s, complete=True, history=[dict(spp=512, db=40.000001)]))
