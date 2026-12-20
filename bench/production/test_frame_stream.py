"""Exercise the Blender-free portion of intra-frame export."""
import gzip
import io
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest

import numpy as np

from frame_stream import CaptureBuffers, GeometryWriter, Pages, png_layout, publish_batch, rgba8
from layer_batch import groups


class Mesh:
    type = "MESH"
    hide_render = False

    def __init__(self):
        self.data = NS(vertices=[1, 2, 3])

    def as_pointer(self):
        return id(self)


def layer(name, *objects):
    coll = NS(hide_render=False, objects=objects)
    root = NS(exclude=False, collection=coll, children=[])
    return NS(name=name, use=True, use_pass_vector=False, material_override=None,
              world_override=None, layer_collection=root)


class FrameStream(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def test_groups_by_render_membership(self):
        a, b = Mesh(), Mesh()
        views = [layer("ignored"), layer("A", a), layer("B", b), layer("C", a), layer("D", a)]
        views[0].use = False
        views[4].use_pass_vector = True
        sc = NS(as_pointer=lambda: 1, frame_current=12, frame_subframe=0, view_layers=views)
        self.assertEqual(groups(sc), [[1, 3], [2], [4]])
        views[3].layer_collection.children = [views[2].layer_collection]
        self.assertEqual(groups(sc), [[1], [2], [3], [4]])
        views[2].layer_collection.exclude = True
        self.assertEqual(groups(sc), [[1, 3], [2], [4]])
        views[3].material_override = Mesh()
        self.assertEqual(groups(sc), [[1], [2], [3], [4]])

    def test_owned_ordered_deflate(self):
        path = self.root / "geometry.bin"
        buf = np.arange(241, dtype=np.uint32)
        original = buf.tobytes()
        with GeometryWriter(path, 15) as stream:
            self.assertEqual(stream.write(buf), len(original))
            buf.fill(0)
            self.assertLessEqual(stream.buffered, 15)
            stream.write(b"tail")
            self.assertEqual(stream.tell(), len(original) + 4)
        self.assertEqual(gzip.decompress(path.read_bytes()), original + b"tail")

    def test_capture_buffers_spill_and_displacement(self):
        for limit in [1, 4096]:
            for patched in (True, False):
                folder = self.root / (str(limit) + str(patched))
                folder.mkdir()
                staged = CaptureBuffers(folder, limit)
                with GeometryWriter(staged.mesh, 20) as stream:
                    stream.write(b"mesh" * 60)
                staged.placements.write(b"pose")
                with gzip.open(staged.source(), "rb") as f:
                    self.assertEqual(f.read(), b"mesh"*60)
                path = folder / "geometry.bin"
                self.assertFalse(path.exists())
                if patched:
                    path.write_bytes(gzip.compress(b"altered"))
                staged.publish(patched, True)
                self.assertEqual(gzip.decompress(path.read_bytes()), b"altered" if patched else b"mesh"*60)
                self.assertEqual((folder/"instances.bin").read_bytes(), b"pose")
                self.assertTrue(staged.mesh.closed and staged.placements.closed)

    def test_displaced_mesh_stream_rewinds_for_each_view(self):
        import threading
        from unittest.mock import patch

        for index in (1, 3):
            (self.root / str(index)).mkdir()
        buf = CaptureBuffers(self.root / "1")
        buf.mesh.close()
        buf.mesh = buf.displaced()
        with gzip.open(buf.mesh, "wb") as dest:
            dest.write(b"mesh" * 200)
        payload = buf.publish(False, False, True)
        ready = threading.Event()
        with patch("builtins.print", side_effect=lambda *a, **kw: ready.set()):
            worker = threading.Thread(target=publish_batch, args=(self.root, [1, 3], payload), daemon=True)
            worker.start()
            self.assertTrue(ready.wait(3))
            for index in (1, 3):
                path = self.root / str(index) / "geometry.bin"
                self.assertTrue(path.is_fifo())
                with gzip.open(path, "rb") as data:
                    self.assertEqual(data.read(), b"mesh" * 200)
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(payload.closed)

    def test_direct_patch_preserves_adjacent_corners_and_placement_sequence(self):
        import threading
        from unittest.mock import patch
        from frame_stream import DirectMesh

        buf = CaptureBuffers(self.root)
        buf.mesh.close()
        buf.mesh = None
        buf.direct = DirectMesh(5)
        raw = np.arange(72, dtype=np.float32).reshape(3, 3, 8)
        buf.direct.data.write(raw.tobytes())
        buf.direct.seal()
        with self.assertRaises(ValueError):
            buf.direct.edit(1, 1)
        with self.assertRaises(ValueError):
            buf.direct.edit(192, 2)
        buf.direct.edit(96, 1)[:, :, 2] += 3
        raw[1, :, 2] += 3
        buf.placements.write(bytes(range(68)))
        batch = buf.publish(False, True, True)
        for i in ("1", "2"):
            (self.root/i).mkdir()
        ready = threading.Event()
        with patch("builtins.print", side_effect=lambda *a, **kw: ready.set()):
            t = threading.Thread(target=publish_batch, args=(self.root, [1, 2], batch), daemon=True)
            t.start()
            self.assertTrue(ready.wait(3))
            for i in ("1", "2"):
                self.assertEqual((self.root/i/"geometry.bin").read_bytes(), raw.tobytes())
                self.assertEqual((self.root/i/"instances.bin").read_bytes(), bytes(range(68)))
            t.join(3)
        self.assertFalse(t.is_alive())
        self.assertTrue(buf.direct.data.closed and buf.placements.closed)

    def test_direct_catcher_and_empty_placements(self):
        from frame_stream import DirectMesh

        for retain in (False, True):
            buf = CaptureBuffers(self.root)
            buf.mesh.close()
            buf.mesh = None
            buf.direct = DirectMesh(2)
            buf.direct.data.write(b"z"*96)
            buf.direct.seal()
            batch = buf.publish(False, True, retain)
            if retain:
                self.assertEqual(list(batch), ["geometry.bin"])
                batch["geometry.bin"].close()
            else:
                self.assertIsNone(batch)
                self.assertEqual((self.root/"geometry.bin").read_bytes(), b"z"*96)
            self.assertTrue(buf.direct.data.closed and buf.placements.closed)

    def test_pages_only_reuse_unchanged_files(self):
        values = np.array([1, .1, .5, .5], np.float32)
        src = NS(original=NS(as_pointer=lambda: 5), size=(1, 1),
                 colorspace_settings=NS(name="sRGB"), alpha_mode="STRAIGHT",
                 is_float=False, source="FILE", is_dirty=False, packed_files=[],
                 pixels=NS(foreach_get=lambda a: a.__setitem__(slice(None), values)))
        pages = Pages(self.root / "pages")
        a, b, c, d = [self.root / x for x in "abcd"]
        pages.store(src, True, a)
        pages.store(src, True, b)
        self.assertTrue(a.samefile(b))
        src.colorspace_settings.name = "Non-Color"
        pages.store(src, True, c)
        self.assertFalse(a.samefile(c))
        self.assertEqual([p.read_bytes()[0] for p in (a, c)], [128, 255])
        src.is_dirty = True
        pages.store(src, True, d)
        self.assertFalse(d.samefile(c))
        self.assertEqual((pages.hits, pages.misses, pages.saved), (1, 3, 16))
        with self.assertRaises(ValueError):
            rgba8(np.full(4, np.nan, np.float32), "sRGB", "NONE")

    def test_png_matches_rna_bottom_up_and_alpha(self):
        from PIL import Image
        from frame_stream import decode_png
        source = np.arange(16, dtype=np.uint8).reshape(2, 2, 4) * 16
        f = io.BytesIO()
        Image.fromarray(source).save(f, format="PNG")
        data = f.getvalue()
        self.assertFalse(png_layout(data[:22]))
        for i, (space, mode) in enumerate([("sRGB", "STRAIGHT"), ("Raw", "STRAIGHT"), ("sRGB", "NONE")]):
            out = self.root / str(i)
            decode_png(data, space, mode, out)
            pixels = source[::-1].astype(np.float32) / 255
            self.assertEqual(out.read_bytes(), rgba8(pixels, space, mode).tobytes())

    def test_holdout_subset_requires_same_instances_and_only_masked_hits(self):
        from holdout_batch import reduce_spec
        import copy
        base = dict(blocks=[["x", 9], ["y", 27], ["p", 5]], triangles=41,
                    layer_blocks=[dict(flags=0, outside=True), dict(flags=1), dict(flags=2)],
                    instance_assets=[[1, 3]], curves=1, curve_material="hair",
                    path_hair=[dict(object="Emitter")], expanded_triangles=333)
        reduced = copy.deepcopy(base)
        self.assertTrue(reduce_spec(reduced, set()))
        self.assertEqual(reduced["instance_assets"], [[0, 2]])
        self.assertEqual(reduced["keep_blocks"], [False, True, True])
        self.assertEqual(reduced["blocks"], base["blocks"][1:])
        self.assertEqual((reduced["triangles"], reduced["expanded_triangles"]), (32, 324))
        self.assertEqual(reduced["curves"], 0)
        self.assertNotIn("curve_material", reduced)
        self.assertFalse(reduce_spec(copy.deepcopy(base), {"Emitter"}))
        missing = copy.deepcopy(base)
        missing["layer_blocks"][1]["outside"] = True
        self.assertFalse(reduce_spec(missing, set()))
        unsupported = copy.deepcopy(base)
        unsupported["layer_blocks"][1]["flags"] = 0
        self.assertFalse(reduce_spec(unsupported, set()))
