"""Offline regression tests for paired scoring, animated films and light-link masks."""
import gzip
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from film import vectors
from paired import archive
from quality import check_source, compare_pairs, error_budget, mask_scores, pair, regions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from layer_capture import LayerCapture, receivers
from layer_strands import controls
from layer_fields import pack


class Calibration(unittest.TestCase):
    def test_legacy_cycles_logs_bound_to_native_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/"original.blend"
            path.write_bytes(b"blend")
            (folder/"cycles.log").write_text(f'00:00 blend | Read blend: "{path.resolve()}"\n')
            old = dict(frame=12)
            new = dict(old, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            (folder/"graph.json").write_text(json.dumps(new))
            self.assertEqual(check_source(old, [folder], [folder], path), new)
            self.assertEqual(check_source(new, [folder], [folder], None), new)
            with self.assertRaises(ValueError):
                check_source(old, [folder], [folder], None)
            path.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                check_source(old, [folder], [folder], path)
            with self.assertRaises(ValueError):
                check_source(dict(new, frame=13), [folder], [folder], None)

    def test_thin_matte_does_not_disappear_below_half_opacity(self):
        def frame(a):
            return {"Layer.Combined": np.array([[[0., 0., 0., a]]]),
                    "Layer.Depth": np.ones((1, 1, 1))}
        rows = list(mask_scores("mask", "Layer.Combined", Ellipsis, [frame(.1)]*2,
                                {"Neo": [frame(0.), frame(.1)]}))
        self.assertEqual(rows[0]["mismatch"], 0.)
        self.assertEqual(rows[0]["support_iou"], 0.)
        self.assertEqual(rows[1]["support_iou"], 1.)
        self.assertAlmostEqual(rows[0]["mae"], .1)

    def test_reference_swap_can_reverse_a_single_seed(self):
        a = np.ones((6, 3), np.float32)
        results = list(compare_pairs("test", [a, a*1.5],
                                     {"Cycles": [a, a*3], "Neo": [a*1.25, a*1.25]}))
        for row in results:
            self.assertTrue(row["both_seeds_pass"])
            self.assertTrue(row["error_pass"])
            self.assertFalse(row["all_four_pass"])
            self.assertAlmostEqual(row["worst_gap_mse"], .0625)

    def test_archive_preserves_every_byte(self):
        data = b"NBF3" + np.arange(15000, dtype="<f4").tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "layer.nbf"
            source.write_bytes(data)
            archive(folder)
            self.assertFalse(source.exists())
            with gzip.open(folder / "layer.nbf.gz", "rb") as f:
                self.assertEqual(f.read(), data)

    def test_individual_seeds_and_signed_noise_floor(self):
        a = np.ones((4, 4, 3), np.float32)
        metrics = error_budget([a, a], [a*.5, a*1.5])
        self.assertEqual(metrics["individual_nrmse"], .5)
        self.assertEqual(metrics["signed_energy_delta"], 0)
        self.assertEqual(metrics["systematic_mse_rel"], -.25)
        self.assertAlmostEqual(metrics["single_noise_rel"], 2**-.5)
        same = error_budget([a*.75, a*1.25], [a*2, a*2])
        self.assertEqual(same["systematic_mse_rel"], 1-.25**2)
        self.assertEqual(same["cross_mse_rel"], 1.)
        self.assertEqual(same["reference_share_of_mse"], .25**2)
        self.assertEqual(same["single_noise_rel"], 0)
        self.assertEqual(same["signed_energy_delta"], 1.)

    def test_reject_nonfinite_and_thumbnail(self):
        with self.assertRaises(ValueError):
            pair(np.array([np.nan]), np.zeros(1))
        with self.assertRaises(ValueError):
            pair(np.zeros(2), np.zeros(1))
        with self.assertRaises(ValueError):
            next(regions([{"Composite.Combined": np.ones((80, 160, 4))}]))

    def test_deforming_surface_projection_and_bounds(self):
        pos = np.zeros((2, 8, 3), np.float32)
        pos[0, 0] = 7, .25, .5
        obj = np.zeros((2, 8), np.float32)
        obj[0, 0] = 1
        blocks = [[0, 1]]
        track = np.zeros((1, 3, 3, 3), np.float32)
        track[0, 1, 1, 0] = -1.
        track[0, 2, 2, 1] = 1.
        track[0, 2, 2, 2] = 2.
        proj = np.array([np.eye(4)]*3)
        proj[2, 3, 2] = 1
        data = [dict(projection=proj, deform=5, first_triangle=7)]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            np.save(folder/"deform5.npy", track)
            result = vectors(pos, obj, blocks, data, folder)
            np.testing.assert_allclose(result[0, 0], [-1, 0, 0, -.25])
            self.assertEqual(np.count_nonzero(result), 2)
            pos[0, 0, 0] = 8
            with self.assertRaises(ValueError):
                vectors(pos, obj, blocks, data, folder)

    def test_independent_shadow_and_receiver_membership(self):
        def rule(name, state):
            return receivers(NS(objects=[NS(name=name)], children=[], collection_children=[],
                                collection_objects=[NS(light_linking=NS(link_state=state))]))
        a = LayerCapture.__new__(LayerCapture)
        a.links = [(None, None), (rule("floor", "INCLUDE"), rule("floor", "EXCLUDE")),
                   (None,rule("hero","EXCLUDE"))]
        a.result = {"lights":[dict(energy=1)]*3}
        a.metadata = [dict(receiver=n) for n in ["hero","floor","other"]]
        a.finish()
        self.assertEqual(a.result["link_bits"], [0,1,2])
        self.assertEqual([(m["deny"],m["skip_shadow"]) for m in a.metadata], [(1,2),(0,1),(1,0)])

    def test_hair_radii_and_missing_child_tip(self):
        path = np.zeros((2, 4, 3))
        path[0, :, 0] = [-1, 0, 1, 0]
        data, good = controls(path, NS(shape=0, radius_scale=.1, tip_radius=.1,
                                        root_radius=1, use_close_tip=True), 2)
        np.testing.assert_array_equal(good, [True,False])
        np.testing.assert_allclose(data[0, :, 0], [-1, 0, 1, 1])
        np.testing.assert_allclose(data[0, :, 3], [.1, .055, 0, 0])

    def test_corner_fields_keep_dense_stride(self):
        ops = [["corner_field", i, [], []] for i in range(3)]
        values = np.zeros((3, 2, 3, 4), dtype="f")
        values[0,0,2] = 1.
        values[2,0,2] = .75
        live = pack({"node_graph":{"ops":ops}}, values)
        self.assertEqual(live, [0,2])
        self.assertEqual(ops[1], ["constant",0,[],[[0.,0.,0.,0.]]])
        self.assertEqual([ops[i][1] for i in live], [16,17])
