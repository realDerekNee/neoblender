import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np

import cache
from chart_stream import Pages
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


class ChartStream(unittest.TestCase):
    def setUp(self):
        self.material = SimpleNamespace(name_full="linked [lib.001]")
        self.tile = (self.material, "Diffuse", 0, "Color")
        self.baker = SimpleNamespace(tiles=[self.tile]*15, table={self.material.name_full: {}},
                                     planes={}, hair_grid=set(), append_specular=lambda: None)
        self.pages = Pages(self.baker)

    def test_complete_pages_and_specular_tail(self):
        def append():
            self.baker.tiles.append((*self.tile[:3], "Specular"))
        self.baker.append_specular = append
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            self.pages.flush()
            self.assertFalse(self.pages.pages)
            self.baker.tiles.append(self.tile)
            self.pages.flush()
            self.pages.flush()
            self.pages.flush(final=True)
        pages = [json.loads(s.removeprefix("CHART ")) for s in stream.getvalue().splitlines()]
        self.assertEqual([p["page"] for p in pages], [0, 1])
        self.assertEqual([len(p["rows"]) for p in pages], [16, 1])
        self.assertEqual(pages[1]["rows"][0][3], "Specular")

    def test_late_chart_dependencies_reject_early_page(self):
        self.baker.tiles.append(self.tile)
        with contextlib.redirect_stdout(io.StringIO()):
            self.pages.flush()
            self.baker.planes[self.material.name_full] = (np.zeros(3), np.ones(3))
            with self.assertRaises(ValueError):
                self.pages.flush(final=True)

    def test_worker_assignment_keeps_global_page_numbers(self):
        import runpy
        import sys
        saved = sys.path[:]
        self.addCleanup(setattr, sys, "path", saved)
        launcher = runpy.run_path(str(Path(__file__).with_name("run.py")))
        pool = launcher["ChartWorkers"].__new__(launcher["ChartWorkers"])
        pool.next_page = 0
        pool.workers = [(SimpleNamespace(stdin=io.StringIO()), None) for _ in range(2)]
        for i in range(7):
            pool.submit(json.dumps({"page": i}) + "\n")
        with self.assertRaises(ValueError):
            pool.submit('{"page": 6}\n')
        self.assertEqual([[json.loads(line)["page"] for line in p.stdin.getvalue().splitlines()]
                          for p, _ in pool.workers], [[0, 2, 4, 6], [1, 3, 5]])
