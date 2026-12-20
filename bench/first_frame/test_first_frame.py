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


class ChartStream(unittest.TestCase):
    def test_early_page_requires_all_material_inputs(self):
        from chart_stream import manifest, publish_prediction
        self.baker.tiles.append(self.tile)
        plan = manifest(self.baker, 0)
        with tempfile.TemporaryDirectory(dir="target") as tmp:
            folder = Path(tmp)
            scratch = folder / "predicted0.tga"
            final = folder / "mip0.tga"
            final.write_bytes(b"unchanged")
            for field in ("page", "rows", "planes", "hair", "bump"):
                scratch.write_bytes(b"unconfirmed")
                self.assertFalse(publish_prediction(folder, plan, dict(plan, **{field: None})))
                self.assertFalse(scratch.exists())
                self.assertEqual(final.read_bytes(), b"unchanged")
            scratch.write_bytes(b"confirmed")
            self.assertTrue(publish_prediction(folder, plan, json.loads(json.dumps(plan))))
            self.assertEqual(final.read_bytes(), b"confirmed")
            self.assertFalse(scratch.exists())

    def test_bundle_names_do_not_leak_producer_device(self):
        from pack import package_name
        key = "ab" * 16
        for device in ("123", "deadbeef"):
            self.assertEqual(package_name(f"render-{device}-{key}.metallib"), f"render-{key}.metallib")
        for name in ("../archive", "render-1-0.metallib", f"render-1-{key}.tmp"):
            with self.assertRaises(ValueError):
                package_name(name)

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
        pool.events = []
        pool.next_page = 0
        pool.workers = [(SimpleNamespace(stdin=io.StringIO()), None) for _ in range(2)]
        pool.page_workers = len(pool.workers)
        for i in range(7):
            pool.submit(json.dumps({"page": i}) + "\n")
        with self.assertRaises(ValueError):
            pool.submit('{"page": 6}\n')
        self.assertEqual([[json.loads(line)["page"] for line in p.stdin.getvalue().splitlines()]
                          for p, _ in pool.workers], [[0, 2, 4, 6], [1, 3, 5]])

    def test_bounded_hint_uses_only_uncompressed_blender_tail(self):
        import runpy
        import sys
        saved = sys.path[:]
        self.addCleanup(setattr, sys, "path", saved)
        predict = runpy.run_path(str(Path(__file__).with_name("run.py")))["predict_glass"]
        with tempfile.TemporaryDirectory(dir=Path("target")) as tmp:
            src = Path(tmp, "example.blend")
            src.write_bytes(b"BLENDER-v279...ShaderNodeBsdfGlass")
            self.assertTrue(predict(src))
            src.write_bytes(b"BLENDER-v279...ShaderNodeBsdfRefraction")
            self.assertTrue(predict(src))
            src.write_bytes(b"opaque ... ShaderNodeBsdfGlass")
            self.assertFalse(predict(src))
            src.write_bytes(b"BLENDER-v279...ShaderNodeBsdfPrincipled")
            self.assertFalse(predict(src))

    def test_hints_are_ordered_and_never_reach_full_refinement(self):
        import runpy
        import sys
        self.addCleanup(setattr, sys, "path", sys.path[:])
        cls = runpy.run_path(str(Path(__file__).with_name("run.py")))["ChartWorkers"]
        pool = cls.__new__(cls)
        pool.next_page = pool.next_hint = 0
        pool.events, pool.pages = [True, True], []
        pool.workers = [(SimpleNamespace(stdin=io.StringIO()), None) for _ in range(2)]
        pool.page_workers = len(pool.workers)
        for i in range(3):
            pool.hint(json.dumps(dict(page=i, hint=True)) + "\n")
        self.assertEqual(pool.next_page, 0)
        self.assertFalse(pool.pages)
        with self.assertRaises(ValueError):
            pool.hint('{"page": 1, "hint": true}\n')
        pool.submit('{"page": 0}\n')
        self.assertEqual(pool.pages, ['{"page": 0}\n'])
        with self.assertRaises(ValueError):
            pool.hint('{"page": 3, "hint": true}\n')

    def test_progressive_order_and_missing_messages(self):
        import runpy
        import sys
        saved = sys.path[:]
        self.addCleanup(setattr, sys, "path", saved)
        launcher = runpy.run_path(str(Path(__file__).with_name("run.py")))
        def events(text):
            return launcher["Events"](SimpleNamespace(stdout=io.StringIO(text)), io.StringIO())
        stream = events('noise\nMIP {"tiles":2}\nPAGE 0\n')
        self.assertEqual(stream.receive("MIP"), {"tiles":2})
        self.assertEqual(stream.receive("PAGE"), 0)
        with self.assertRaises(RuntimeError):
            stream.receive("PAGE")
        with self.assertRaises(RuntimeError):
            events("PAGE 2\n").receive("MIP")
        pool = launcher["ChartWorkers"].__new__(launcher["ChartWorkers"])
        pool.workers = [(SimpleNamespace(stdin=io.StringIO()), None)]
        pool.page_workers = len(pool.workers)
        pool.pages = ["test"]
        pool.upgrading = False
        pool.events = [events("PAGE 1\n")]
        with self.assertRaises(ValueError):
            pool.refine(SimpleNamespace(stdin=io.StringIO()), 1)


class ParallelGeometryTest(unittest.TestCase):
    def test_interleaved_writes_keep_offsets_and_reverse_winding(self):
        from parallel_geometry import ParallelGeometry
        points = np.eye(3, dtype=np.float32)
        ids = np.arange(3, dtype=np.int32)
        record = (points, ids, points, None, ids.reshape(1,3))
        matrix = np.diag([-1., 1., 1., 1.]).astype(np.float32)
        profile = {"write_ms": 0.}
        with tempfile.TemporaryFile(dir="target") as f:
            with ParallelGeometry(f, profile) as writer:
                for _ in range(6):
                    f.write(b"header")
                    writer.submit(record, matrix)
            f.seek(0)
            for _ in range(6):
                self.assertEqual(f.read(6), b"header")
                data = np.frombuffer(f.read(96), "<f4").reshape(3, 8)
                np.testing.assert_array_equal(data[:, :3], matrix[:3,:3][::-1])
                np.testing.assert_array_equal(data[:, 3:6], data[:, :3])
                self.assertFalse(data[:, 6:].any())
            self.assertEqual(f.read(), b"")
        self.assertEqual(profile["parallel_triangles"], 6)

    def test_bad_worker_input_never_announces_geometry(self):
        from parallel_geometry import ParallelGeometry
        points = np.full((3,3), np.nan, np.float32)
        ids = np.arange(3, dtype=np.int32)
        with tempfile.TemporaryFile(dir="target") as f, self.assertRaises(ValueError):
            with ParallelGeometry(f, {"write_ms": 0.}) as writer:
                writer.submit((points, ids, points, None, ids.reshape(1,3)), np.eye(4,dtype=np.float32))


class QualityTest(unittest.TestCase):
    def test_open_comparison_separates_compiled_and_reused_inputs(self):
        from compare_opens import check_route
        stages = dict(library=1, pipeline=1, denoiser_compile=1)
        row = dict(direct=True, still_only=True, runs=1, seed=42, seeds=[42], pipeline=True,
                   variant=23, early_materials=True, stream_charts=True, mip_size=192,
                   refinement={"device": "metal"}, file_to_png_ms=10, stages=stages)
        check_route(row, "cold")
        packed = dict(row, variant=None, pipeline_pack=True, stages={"bundle_hit": 1})
        check_route(packed, "distributed")
        check_route(dict(packed, early_materials=False), "on_demand")
        check_route(dict(packed, early_materials=False, cache_hit=True), "cached")
        for bad in (dict(row, cache_hit=True), dict(row, pipeline_pack=True),
                    dict(row, stages=dict(stages, bundle_hit=1)), dict(row, stages={}),
                    dict(row, blender_pool=True), dict(row, file_to_png_ms=float("nan")), packed):
            with self.assertRaises(ValueError):
                check_route(bad, "cold")
        with self.assertRaises(ValueError):
            check_route(dict(packed, stages={"bundle_miss": 1}), "distributed")

    def test_second_anchor_and_detail_both_veto(self):
        from gate import score_pair
        from PIL import Image
        im = Image.new("RGB", (32,32))
        anchors = [im, Image.new("RGB", (32,32), (20,30,80))]
        low = np.array([0.,0.,0.])
        gate = np.array([0.,0.,90.])
        self.assertTrue(score_pair(im, anchors, [gate,low])["qualifies"])
        self.assertFalse(score_pair(im, anchors, [gate,gate])["qualifies"])
        with self.assertRaises(ValueError):
            score_pair(im, anchors[:1], [gate])


    def test_gate_uses_the_best_of_each_metric_and_median_latency(self):
        from gate import evaluate
        from PIL import Image
        with tempfile.TemporaryDirectory(dir="target") as tmp:
            base = Path(tmp)
            other = base / "other"
            other.mkdir()
            common = dict(name="scene", device=["GPU"], frame=1, width=8, height=8,
                          exposure=0., blender="test", denoise=True, spp=4, seeds=[42], ref=False)
            for folder, val, ms in ((base, 40, 200), (other, 120, 300)):
                (folder / "cycles.json").write_text(json.dumps(dict(common, file_to_png_ms=ms)))
                Image.new("RGB", (8, 8), (val,)*3).save(folder / "cycles.png")
            for name, val in (("refA", 41), ("refB", 121)):
                row = dict(common, denoise=False, spp=512, ref=True, seeds=[val])
                (base / (name+".json")).write_text(json.dumps(row))
                Image.new("RGB", (8, 8), (val,)*3).save(base / (name+".png"))
            one = evaluate(base, base, [])
            both = evaluate(base, base, [], [other])
            self.assertEqual(both["cycles_ms"], 250)
            self.assertEqual(both["gates"][0], one["gates"][0])
            self.assertGreater(both["gates"][1][0], one["gates"][1][0])
            neo = dict(common, file_to_png_ms=200, device="metal", agx_exact=True, denoiser="test",
                       pipeline=True, variant=1234, pipeline_pack=True)
            (base / "neo.json").write_text(json.dumps(neo))
            Image.new("RGB", (8, 8), (40,)*3).save(base / "neo.png")
            packed = evaluate(base, base, ["neo"])["measured"]["neo"]
            self.assertFalse(packed["cold"])
            self.assertFalse(packed["meets_target"])
            with self.assertRaises(ValueError):
                evaluate(base, base, [], [base])
            common.update(seeds=[77], file_to_png_ms=300)
            (other / "cycles.json").write_text(json.dumps(common))
            with self.assertRaises(ValueError):
                evaluate(base, base, [], [other])


if __name__ == "__main__":
    unittest.main()
