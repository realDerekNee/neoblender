"""First-open handoff tests without Blender or Metal."""

import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from PIL import Image

from export_cache import image_digest
from material_pool import WorkerAtlas, layout_hint, packed, stream_key


class MaterialPool(unittest.TestCase):
    def setUp(self):
        sandbox = tempfile.TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.root = Path(sandbox.name)
        self.worker = self.root / "worker-0"
        self.worker.mkdir()
        data = io.BytesIO()
        Image.new("RGBA", (4, 2), (1, 2, 3, 255)).save(data, "PNG")
        entry = SimpleNamespace(data=data.getvalue())
        self.im = SimpleNamespace(
            source="FILE",
            is_dirty=False,
            packed_files=[entry],
            packed_file=entry,
            alpha_mode="STRAIGHT",
            colorspace_settings=SimpleNamespace(name="sRGB"),
            as_pointer=lambda: 7,
        )
        self.writer = WorkerAtlas(self.root, "version", 1)

    def test_digest_and_layout(self):
        for data in (b"", b"a\x00b" * 1025, packed(self.im), bytearray(b"xyz")):
            self.assertEqual(image_digest(data), hashlib.sha256(data).hexdigest())
        self.assertEqual(layout_hint(packed(self.im)), ("PNG", (4, 2, False)))
        self.im.is_dirty = True
        self.assertIsNone(packed(self.im))
        self.im.is_dirty = False
        self.im.source = "TILED"
        self.assertIsNone(packed(self.im))

    def prepare(self):
        shape = self.writer.layout(self.im)
        self.assertEqual(shape, (4, 2, False))
        self.writer.store(self.im, "sRGB", 4, 2, True, 2, 9)
        key = stream_key("version", image_digest(packed(self.im)), "PNG", shape, self.im)
        (self.worker / "images.json").write_text(json.dumps({key: 4}))
        (self.worker / "done").write_text("{}")
        return self.worker / "node4.rgba"

    def test_link_preserves_destination_index_and_metadata(self):
        src = self.prepare()
        src.write_bytes(bytes(range(32)))
        stats = self.writer.finish()
        self.assertTrue(src.samefile(self.root / "node9.rgba"))
        self.assertEqual((stats["imported"], stats["linked"]), (1, 32))
        self.assertEqual(list(self.writer.index.values()), [9])
        self.assertEqual(stats["hits"], 0)

    def test_bad_footprint_or_symbolic_link_never_published(self):
        src = self.prepare()
        src.write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            self.writer.finish()
        self.assertFalse((self.root / "node9.rgba").exists())

    def test_reject_link(self):
        src = self.prepare()
        temp = self.worker / "external"
        temp.write_bytes(bytes(32))
        src.symlink_to(temp)
        with self.assertRaises(ValueError):
            self.writer.finish()

    def test_reject_changed_layout(self):
        self.writer.layout(self.im)
        with self.assertRaises(ValueError):
            self.writer.store(self.im, "sRGB", 4, 4, True, 4, 9)
        with self.assertRaises(ValueError):
            self.writer.store(self.im, "Raw", 4, 2, True, 2, 9)



@unittest.skipUnless(
    (Path(__file__).resolve().parents[2] / "target/release/libnbmesh.dylib").is_file(),
    "build the first-frame mesh library on macOS first",
)
class LocalMesh(unittest.TestCase):
    def draw(self, indices):
        from bulk_mesh import Batch
        import numpy as np

        # Nontrivial order and a shared vertex with distinct normals/UVs.
        v = np.arange(9, dtype="f4").reshape(3, 3)
        corner = np.array([2, 1, 0, 2], dtype="i4")
        n = np.arange(12, dtype="f4").reshape(4, 3) * -0.25
        uv = np.arange(8, dtype="f4").reshape(4, 2) * 0.5
        faces = np.asarray(indices, dtype="i4").reshape(-1, 3)
        stats = dict(write_ms=0)
        with tempfile.TemporaryFile() as stream:
            with Batch(stream, stats) as batch:
                for _ in range(2):
                    batch.submit(
                        (v, corner, n, uv, None), faces, None, None, False, uv, local=True
                    )
            self.assertFalse(batch.jobs)
            stream.seek(0)
            got = np.frombuffer(stream.read(), "f4").reshape(-1, 8)
        order = faces.ravel()
        expected = np.column_stack([v[corner[order]], n[order], uv[order]])
        self.assertEqual(stats["bulk_triangles"], 2 * len(faces))
        np.testing.assert_array_equal(got, np.tile(expected, (2, 1)))

    def test_indices_and_normals_remain_local(self):
        self.draw([1, 3, 2, 0, 2, 1])

    def test_bad_corner_never_dereferenced(self):
        with self.assertRaisesRegex(ValueError, "batch rejected"):
            self.draw([1, 0, -1])
