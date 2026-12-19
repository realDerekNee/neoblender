import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from trace_paths import decode, interface_rehits, peaks


class Traces(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = p = Path(tmp.name)
        (p / "neo_probe32.json").write_text(json.dumps(dict(probe=True, spp=32, seeds=[7, 48], seed=7)))
        (p / "materials.txt").write_text("metal\n")
        (p / "scene.json").write_text(json.dumps(dict(lights=[dict(id="sun", kind=dict(angle_deg=2.0))])))
        for i in range(2):
            data = np.zeros((3, 1, 2, 3), "<f4")
            data[0, 0, 1, :] = 2 * i
            (p / f"neo_probe32-{i}.aov").write_bytes(np.array([2, 1], "<u4").tobytes() + data.tobytes())
        rows = peaks(p, 1)
        (p / "pixels.json").write_text(json.dumps(rows))
        self.assertEqual((rows[0]["x"], rows[0]["seed"]), (1, 48))
        self.assertEqual(rows[0]["fraction"], 1.0)
        self.data = d = np.zeros((32, 64, 20, 4), "<f4")
        d[:, 0, 3, 3] = -1
        d[30, 0, 3, :3] = 64
        d[30, 0, 0, 3] = d[30, 0, 5, 3] = 1
        d[30, 0, 9] = [1, 0.05, 0.05, 112]
        d[30, 0, 12, 3] = float("inf")
        self.trace = p / "paths-1-0-48.bin"

    def test_decode(self):
        self.data.tofile(self.trace)
        (r,) = decode(self.path, self.path)
        self.assertEqual((r["sample"], r["lamp"], r["material"]), (30, "sun", "metal"))
        self.assertAlmostEqual(r["p_select"], 0.05)
        self.assertAlmostEqual(r["light_pdf_sr"], 52.25, delta=0.02)

    def test_face_loops_include_non_peak_paths_only_at_the_same_point(self):
        d = self.data
        d[1:4, :3, 0, 3] = d[1:4, :3, 5, 3] = 1
        d[1:4, :3, 4, 3] = [7, 8, 7]
        d[2, 1, 4, 0] = 1e-7
        d[3, 1, 4, 3] = 7
        d.tofile(self.trace)
        (r,) = interface_rehits(self.path, "metal")
        self.assertEqual((r["samples"], r["same_point"], r["aba"], r["affected"]), (32, 4, 1, 1))
        with self.assertRaises(ValueError):
            interface_rehits(self.path, "missing")
        d.tofile(self.path / "paths-1-0-7.bin")
        with self.assertRaisesRegex(ValueError, "mixed trace"):
            interface_rehits(self.path, "metal")

    def test_wrong_pixel(self):
        self.data[30, 0, 3, 0] = 70
        self.data.tofile(self.trace)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            decode(self.path, self.path)
