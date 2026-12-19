"""Run with python -m unittest discover -s bench/production."""

import json
import tempfile
import unittest
from pathlib import Path

from snapshot import Snapshot


class TestSnapshot(unittest.TestCase):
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

    def test_material_node_sidecars(self):
        path = self.first / "scene.json"
        scene = json.loads(path.read_text())
        path.write_text(json.dumps(dict(scene, node_images=1, node_attributes=1)))
        files = [self.first / name for name in ("node0.rgba", "attr0.rgba")]
        for f in files:
            f.write_bytes(bytes(16))
        self.assertTrue(self.cache.save(self.first, self.stats))
        for f in files:
            f.write_bytes(bytes(15))
            self.miss(self.new())
            f.write_bytes(bytes(16))
        self.assertEqual(self.new().restore(self.second), self.stats)
        for f in files:
            self.assertEqual((self.second / f.name).read_bytes(), bytes(16))

    def test_missing_capture(self):
        (self.first / "world.hdr").unlink()
        self.miss(self.new())
