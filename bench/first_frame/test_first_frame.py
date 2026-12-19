import json
import os
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

import cache
from verify import difference


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.src = self.file("input.blend")
        self.blender = self.file("Blender")
        self.texture = self.file("map")
        self.missing = self.root / "missing"
        self.file("dependencies.json", json.dumps([str(self.texture), str(self.missing)]))
        self.file("scene.json", '{"curves":0,"environment":{}}')
        for n in ("geometry.bin", "overlay.bin", "tiles0.tga"):
            self.file(n)
        self.save()
        self.assertEqual(self.restore(), 4)

    def file(self, name, contents="abc"):
        path = self.root / name
        path.write_text(contents)
        return path

    def save(self):
        return cache.publish(self.root, cache.inputs(self.src, self.blender), time.time_ns(),
                             dict(height=360, atlas_side=4, tiles=10))

    def restore(self, height=360):
        return cache.restore(self.root, cache.inputs(self.src, self.blender), height)

    def test_full_generation(self):
        self.file("neo.png")
        self.assertEqual(self.restore(), 4)
        self.assertIsNone(self.restore(720))
        self.file("tiles0.tga", "def")
        self.assertIsNone(self.restore())
        self.save()
        (self.root / "geometry.bin").unlink()
        self.assertIsNone(self.restore())

    def test_scene(self):
        self.file("input.blend", "def")
        self.assertIsNone(self.restore())

    def test_missing_dependency(self):
        self.file("missing")
        self.assertIsNone(self.restore())

    def test_external_dependency(self):
        before = self.texture.stat()
        self.texture.write_text("def")
        os.utime(self.texture, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertIsNone(self.restore())

    def test_corrupt_manifest(self):
        self.file("inputs.json", "")
        self.assertIsNone(self.restore())

    def test_replaced_dependency(self):
        self.file("other").replace(self.texture)
        self.assertIsNone(self.restore())

    def test_error_image(self):
        a = np.zeros((5, 3, 4), np.uint8)
        b = a.copy()
        b[2, 1] = [0, 255, 1, 9]
        peak, changed, delta = difference(a, b)
        self.assertEqual((peak, changed), (255, 1))
        np.testing.assert_array_equal(delta, b)


if __name__ == "__main__":
    unittest.main()
