"""Receiver-only trace layout and paired conditional radiance checks."""
import gzip
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np

from catcher import baseline, isolate, response


def inputs(folder):
    with gzip.open(folder/"geometry.bin", "wb") as f:
        f.write(b"x"*96 + b"Y"*192 + b"z"*96)
    (folder/"overlay.bin").write_bytes(b"x"*12 + b"Y"*24)
    (folder/"instances.bin").write_bytes(struct.pack("<I", 0) + b"x"*48 + struct.pack("<I", 1) + b"Y"*48)
    return dict(frame=19, width=2, height=1, geometry_gzip=True,
                blocks=[["a", 1, True], ["b", 2, True], ["c", 1]],
                layer_blocks=[dict(flags=0), dict(flags=4, deny=5, deform=4), dict(flags=1)],
                extra_instances=2, instance_assets=[[0, 1], [1, 3]], curves=3, crypto_depth=6)


class ShadowCatcher(unittest.TestCase):
    def test_isolated_planes_and_instances_follow_block_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = inputs(folder)
            temp = folder/"solo"
            temp.mkdir()
            solo = isolate(folder, temp, spec)
            self.assertEqual((temp/"geometry.bin").read_bytes(), b"Y"*192)
            self.assertEqual((temp/"overlay.bin").read_bytes(), b"Y"*24)
            self.assertEqual((temp/"instances.bin").read_bytes(), bytes(4) + b"Y"*48)
            self.assertEqual(solo["instance_assets"], [[0, 1]])
            self.assertEqual(solo["layer_blocks"], [dict(flags=4, deny=5)])
            self.assertEqual(solo["triangles"], 2)
            self.assertEqual(solo["curves"], 0)
            self.assertEqual(spec["layer_blocks"][1]["deform"], 4)

    def test_matching_sample_budget_and_covered_radiance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            spec = inputs(folder)
            spec["catcher_seed"] = 42

            def dispatch(scene, job, log):
                film = np.zeros((26, 1, 2, 3), "<f4")
                film[3+15, ..., 1] = .5
                film[3+21, 0, 0] = [1., 2., 4.]
                with (Path(job["out"])/"layer.nbf").open("wb") as f:
                    f.write(struct.pack("<4s4I", b"NBF3", 2, 1, 8, 26))
                    film.tofile(f)

            baseline(folder, spec, dict(seed=42, spp=8), dispatch)
            weight = np.full((1, 2, 1), .25, np.float32)
            received = np.ones((1, 2, 3), np.float32)
            ratio = response(folder, spec, 8, received, weight)
            np.testing.assert_equal(ratio[0, 0], [2., 1., .5])
            np.testing.assert_equal(ratio[0, 1], np.ones(3))
            with self.assertRaises(ValueError):
                response(folder, spec, 12, received, weight)
            with self.assertRaises(ValueError):
                response(folder, dict(spec, catcher_seed=3), 8, received, weight)
