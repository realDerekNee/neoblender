import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from compare_guides import check_radiance, isolate_guides, paired_probe
from compare_probes import concentration
from noise_bands import budget, detail_mask


class NoiseBandsTests(unittest.TestCase):
    def test_partition_with_nonlinear_display(self):
        a, b, x, r = [np.full((3, 4, 3), i, dtype=np.float32) for i in (6, 10, 12, 9)]
        mask = detail_mask(a)
        d = budget(x, a, b, r, mask)
        self.assertEqual(d["noise"], 4)
        self.assertEqual(d["split"], 12)
        self.assertEqual(d["nonlinear"], -7)
        self.assertEqual(d["mse"], d["noise"] + d["split"] + d["nonlinear"])
        self.assertEqual(d, budget(x, b, a, r, mask))
        self.assertLess(budget(r, a, b, r, mask)["split"], 0)

    def test_guide_ab_requires_same_beauty(self):
        a = np.zeros((3, 2, 4, 3), np.float32)
        b = a.copy()
        b[1:] += 1
        check_radiance(a, b)
        b[0, 0, 0, 1] = 1.0e-9
        with self.assertRaises(ValueError):
            check_radiance(a, b)

    def test_variance_is_ranked_by_pixel(self):
        d = np.ones((20, 50, 3))
        d[0, 0] = [30, 0, 0]
        z = concentration(d)
        self.assertAlmostEqual(z["top10_fraction"], 19 / 1009)
        self.assertAlmostEqual(z["top_1_per_mille_fraction"], 10 / 1009)
        with self.assertRaises(ValueError):
            concentration(np.zeros_like(d))

    def test_probe_cannot_relabel_one_radiance_as_two_seeds(self):
        with tempfile.TemporaryDirectory() as base:
            d = Path(base)
            meta = dict(probe=True, ref=True, spp=32, width=2, height=1, seeds=[42, 83])
            sidecar = d / "neo_probe32.json"
            sidecar.write_text(json.dumps(meta))

            def save(i, x):
                planes = np.zeros((3, 1, 2, 3), "<f4")
                planes[0, 0, 0, 0] = x
                planes[1:] = i
                with (d / f"neo_probe32-{i}.aov").open("wb") as f:
                    np.array([2, 1], "<u4").tofile(f)
                    planes.tofile(f)

            save(0, 1.0)
            save(1, 1.0)
            with self.assertRaisesRegex(ValueError, "duplicate radiance"):
                paired_probe(d, "neo")
            save(1, 2.0)
            self.assertEqual(paired_probe(d, "neo")[0], [42, 83])
            for change in (dict(spp=16), dict(height=2), dict(seeds=[42, 42]), dict(ref=False)):
                sidecar.write_text(json.dumps(meta | change))
                with self.assertRaises(ValueError):
                    paired_probe(d, "neo")

    def test_offline_guides_have_no_timing_and_preserve_each_source(self):
        with tempfile.TemporaryDirectory() as base:
            home = Path(base)
            meta = dict(
                probe=True,
                ref=True,
                name="example",
                spp=32,
                width=3,
                height=2,
                seeds=[42, 83],
                exposure=0.1,
                light_sampling="auto",
                smooth_falloff=True,
                diffuse=None,
                no_walk=False,
                ms=[1, 2],
            )
            for label in ("old", "new"):
                d = home / label
                d.mkdir()
                if label == "old":
                    meta["experiment"] = "legacy"
                else:
                    meta.pop("experiment")
                (d / "neo_probe32.json").write_text(json.dumps(meta))
                for seed in (0, 1):
                    planes = np.full((3, 2, 3, 3), float(label == "new"), dtype="<f4")
                    planes[0] += seed
                    with (d / f"neo_probe32-{seed}.aov").open("wb") as f:
                        np.array([3, 2], "<u4").tofile(f)
                        planes.tofile(f)
            isolate_guides(home, "old", "new", Path("pair"))
            record = json.loads((home / "pair" / "neo_probe32.json").read_text())
            self.assertNotIn("ms", record)
            self.assertEqual(record["different_pixels"], [6, 6])
            for seed, planes in enumerate(paired_probe(home / "pair", "neo")[1]):
                self.assertTrue((planes[0] == 1 + seed).all())
                self.assertTrue((planes[1:] == 0).all())
            with self.assertRaises(FileExistsError):
                isolate_guides(home, "old", "new", Path("pair"))
            meta["seeds"] = [7, 48]
            (home / "new" / "neo_probe32.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "different seeds"):
                isolate_guides(home, "old", "new", Path("invalid"))

    def test_reject_empty_masks(self):
        x = np.ones((2, 2, 3))
        with self.assertRaises(ValueError):
            budget(x, x, x, x, np.zeros((2, 2), bool))
