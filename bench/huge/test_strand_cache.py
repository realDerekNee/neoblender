import tempfile
import unittest
from pathlib import Path

import numpy as np
import snapshot_cache
from strand_cache import (
    BLOCK,
    checked_paths,
    checked_roots,
    copy_paths,
    pack_paths,
    quad_roots,
)


class Export(unittest.TestCase):
    def test_unsupported_build_never_touches_rna(self):
        self.assertIsNone(checked_paths(None, None, 4, 100, 5, b"unknown"))

    def test_multiple_disjoint_pages_and_shortened_tips(self):
        pages = [np.zeros((n, 5, 15), "f") for n in (BLOCK, 3)]
        pages[0][-1, :, :3] = 3
        pages[1][:, :, :3] = 5
        for a in pages:
            a[:, 0, 14].view("i4")[:] = 2
        addresses = [p.ctypes.data for p in pages]
        buf = copy_paths(addresses, BLOCK - 1, 3, 5)
        pages[1].fill(9)
        self.assertEqual(buf[0, 0, 0], 3)
        self.assertEqual(buf[2, 2, 1], 5)
        self.assertFalse(buf[:, 3:].any())
        with self.assertRaises(ValueError):
            copy_paths(addresses, BLOCK, 2, 5)

    def test_quad_emitter_weights_and_legacy_byte_truncation(self):
        w = np.asarray([[0.25, 0.25, 0.125, 0.375]], dtype=np.float32)
        uv = np.asarray([[[0, 0], [1, 0], [1, 1], [0, 1]]], dtype=np.float32)
        np.testing.assert_equal(quad_roots(uv, w), [[0.375, 0.5]])
        b = np.asarray([[[122], [121], [122], [122]]], dtype=np.float32)
        np.testing.assert_equal(
            quad_roots(b, w, byte_color=True), np.float32(121 / 255)
        )
        with self.assertRaises(ValueError):
            quad_roots(uv[:, :3], w)
        self.assertIsNone(checked_roots(None, None, None, 10, 100, 0, [], b"unknown"))

    def test_padding_length_and_zero_width(self):
        xyz = np.zeros((2, 5, 3), "f")
        xyz[0, :3, 0] = [1, 3, 5]
        roots = np.zeros((2, 8), "f")
        roots[:, 3] = [17, 18]
        root, p, t, lost = pack_paths(xyz, roots, (2.0, 0.0, 1.0, 0.0, 1.0, True))
        self.assertEqual(lost, 1)
        np.testing.assert_equal(root[:, 2:4], [[4, 17], [0, 18]])
        np.testing.assert_equal(p[0, :, 0], [1, 1, 3, 5, 5, 5, 5])
        np.testing.assert_equal(p[0, :, 3], [1, 1, 0.5, 0, 0, 0, 0])
        np.testing.assert_equal(t[0], [0, 0, 0.5, 1, 1, 1, 1])
        self.assertFalse(p[1].any())

    def test_verify_all_inputs_on_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "export"
            out = Path(tmp) / "reopen"
            src.mkdir()
            out.mkdir()
            for f in (
                "native.json",
                "images.json",
                "controls.json",
                "points.bin",
                "corners.bin",
                "arcs.bin",
                "channels.bin",
                "roots.bin",
                "instances.bin",
                "node2.rgba",
            ):
                (src / f).write_bytes(b"ab")
            dep = Path(tmp) / "environment.exr"
            doc = {
                "args": {"action": "capture", "source": "capture"},
                "sha256": "abc",
                "sealed": snapshot_cache.seal(src, "abc", ["test"], [str(dep)]),
            }

            def check():
                return snapshot_cache.reopen(src, out, doc, "abc", ["test"])

            self.assertFalse(snapshot_cache.reopen(src, out, doc, "def", ["test"]))
            self.assertFalse(snapshot_cache.reopen(src, out, doc, "abc", ["new"]))
            (src / "points.bin").write_bytes(b"ba")
            self.assertFalse(check())
            (src / "points.bin").write_bytes(b"ab")
            dep.write_text("new")
            self.assertFalse(check())
            self.assertEqual(list(out.iterdir()), [])
            doc["sealed"] = snapshot_cache.seal(src, "abc", ["test"], [str(dep)])
            self.assertTrue(check())
            self.assertTrue((src / "points.bin").samefile(out / "points.bin"))
            self.assertFalse((out / "0.film").exists())
