"""Run with python -m unittest discover -s bench/production."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from snapshot import Snapshot, duplicate_interface


class TestSnapshot(unittest.TestCase):
    def test_only_exact_duplicate_interfaces(self):
        block = np.arange(24, dtype="<f4").reshape(1, 3, 8)
        seen = set()
        glass = dict(transmission=1, alpha=1)
        for material in (dict(transmission=0.7), dict(glass, alpha=0.5), {}):
            for _ in range(2):
                self.assertFalse(duplicate_interface(seen, "g", material, block))
        self.assertFalse(duplicate_interface(seen, "g", glass, block))
        self.assertTrue(duplicate_interface(seen, "g", glass, block.copy()))
        self.assertFalse(duplicate_interface(seen, "g shadow off", glass, block))
        self.assertFalse(duplicate_interface(seen, "g", glass, block[:, ::-1].copy()))
        for i in (0, 3, 6):
            other = block.copy()
            other[0, 1, i] = np.nextafter(other[0, 1, i], np.float32(0))
            self.assertFalse(duplicate_interface(seen, "g", glass, other))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.src = self.base / "input.blend"
        self.src.write_bytes(b"source")
        self.bin = self.base / "Blender"
        self.bin.write_bytes(b"binary")
        self.tex = self.base / "surface.exr"
        self.tex.write_bytes(b"tex")
        self.missing = self.base / "missing.ies"
        self.first = self.base / "one"
        self.second = self.base / "two"
        self.first.mkdir()
        self.second.mkdir()
        self.cache = self.new()
        self.stats = dict(curves=1, tiles=1, triangles=1, lights=0, materials=1)
        scene = dict(self.stats, environment={"hdri_path": str(self.first / "world.hdr")})
        (self.first / "scene.json").write_text(json.dumps(scene))
        (self.first / "dependencies.json").write_text(json.dumps([str(self.tex), str(self.missing)]))
        for name in ["world.hdr", "curves.bin", "geometry.bin", "map0.png", "audit.json", "neo_32.png"]:
            (self.first / name).write_bytes(name.encode())
        self.assertTrue(self.cache.save(self.first, self.stats))

    def new(self, height=1080):
        return Snapshot(self.base, self.src, height, self.bin)

    def miss(self, cache):
        self.assertIsNone(cache.restore(self.second))
        self.assertEqual(list(self.second.iterdir()), [])

    def test_inputs_only(self):
        self.assertEqual(self.new().restore(self.second), self.stats)
        self.assertFalse((self.second / "neo_32.png").exists())
        scene = json.loads((self.second / "scene.json").read_text())
        self.assertEqual(scene["environment"]["hdri_path"], str(self.second / "world.hdr"))
        self.assertEqual((self.second / "map0.png").read_bytes(), b"map0.png")
        self.assertIsNone(self.new().restore(self.second))

    def test_sources(self):
        self.miss(self.new(540))
        for path in [self.src, self.tex, self.first / "geometry.bin", self.first / "map0.png"]:
            before = path.read_bytes()
            path.write_bytes(b"x" * len(before))
            self.miss(self.new())
            path.write_bytes(before)
        self.missing.touch()
        self.miss(self.new())

    def test_malformed(self):
        self.cache.index.write_text("{")
        self.miss(self.new())

    def test_existing_target(self):
        path = self.second / "curves.bin"
        path.write_bytes(b"keep")
        self.assertIsNone(self.new().restore(self.second))
        self.assertEqual(path.read_bytes(), b"keep")

    def test_corner_attribute_is_required_and_verified(self):
        path = self.first / "scene.json"
        data = json.loads(path.read_text())
        path.write_text(json.dumps(dict(data, corner_overlay=True)))
        attr = self.first / "overlay.bin"
        attr.write_bytes(b"corner")
        self.assertTrue(self.cache.save(self.first, self.stats))
        attr.write_bytes(b"broken")
        self.miss(self.new())
        attr.unlink()
        self.miss(self.new())
        attr.write_bytes(b"corner")
        self.assertEqual(self.new().restore(self.second), self.stats)
        self.assertEqual((self.second / "overlay.bin").read_bytes(), b"corner")

    def test_missing_capture(self):
        (self.first / "world.hdr").unlink()
        self.miss(self.new())
