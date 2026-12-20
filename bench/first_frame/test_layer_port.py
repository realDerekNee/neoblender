"""First-frame indexed buffer and material identity controls at 5258a25b."""
import ctypes as ct
from pathlib import Path
import platform
import tempfile
import unittest

import numpy as np

import bulk_mesh


def corners(record, matrix):
    local, ids, normals, tex, ix = record[:5]
    rot = matrix[:3, :3]
    pos = local @ rot.T + matrix[:3, 3]
    v = np.empty((len(ids), 8), np.float32)
    v[:, :3] = np.take(pos, ids, axis=0)
    norm = normals @ np.linalg.inv(rot)
    v[:, 3:6] = norm / np.maximum(np.linalg.norm(norm, axis=-1, keepdims=True), 1.e-20)
    v[:, 6:] = tex if tex is not None else 0.
    if np.linalg.det(rot) < 0:
        ix = ix[:, ::-1]
    return np.take(v, ix, axis=0)


class FirstOpen(unittest.TestCase):
    def test_material_append_rejects_remapping_or_missing_ids(self):
        from blender_host import load_materials
        from types import SimpleNamespace
        from contextlib import contextmanager

        factory = SimpleNamespace(name="Shared")
        for actual in ("Shared", "Shared.001", None):
            @contextmanager
            def load(path, link):
                self.assertFalse(link)
                dest = SimpleNamespace()
                yield SimpleNamespace(materials=["Shared"]), dest
                self.assertEqual(dest.materials, ["Shared"])
                dest.materials = [SimpleNamespace(name_full=actual) if actual else None]
            bpy = SimpleNamespace(data=SimpleNamespace(libraries=SimpleNamespace(load=load),
                                                       materials=[factory]))
            if actual == "Shared":
                self.assertEqual(load_materials(bpy, "input.blend"), 1)
                self.assertNotEqual(factory.name, "Shared")
            else:
                with self.assertRaises(ValueError):
                    load_materials(bpy, "input.blend")



class Buffers(unittest.TestCase):
    def test_interleaved_and_inconsistent_data_are_not_borrowed(self):
        class Element:
            def __init__(self, address, value):
                self.value, self.address = value, address

            def as_pointer(self):
                return self.address

        storage = (ct.c_int32 * 8)(*range(8))
        elements = [Element(ct.addressof(storage)+4*i, i) for i in range(8)]
        buf = bulk_mesh.borrowed(elements, "value", 1, np.int32)
        self.assertFalse(buf.flags.writeable)
        self.assertEqual(list(buf.ravel()), list(range(8)))
        self.assertIsNone(bulk_mesh.borrowed(elements[::2], "value", 1, np.int32))
        elements[-1].value = 1
        self.assertIsNone(bulk_mesh.borrowed(elements, "value", 1, np.int32))


@unittest.skipUnless(platform.system() == "Darwin" and Path("target/release/libnbmesh.dylib").exists(),
                     "build the optional macOS mesh helper first")
class NativeMesh(unittest.TestCase):
    def test_batched_stream_and_interleaved_fallback(self):
        rng = np.random.default_rng(873)
        ref = []
        with tempfile.TemporaryFile(dir="target") as f:
            with bulk_mesh.Batch(f, dict(write_ms=0)) as batch:
                for n in (1, 3, 32, 81, 1023, 4095, 4096, 4097, 78563):
                    if n == 32:
                        ref.append(bytes(96))
                        f.write(ref[-1])
                    xyz = rng.normal(size=(n+2, 3)).astype(np.float32)
                    ids = rng.integers(len(xyz), size=n*3, dtype=np.int32)
                    norm = rng.normal(size=(n*3, 3)).astype(np.float32)
                    uv = rng.random((len(ids), 2), dtype=np.float32) if n%2 else None
                    ix = rng.integers(len(ids), size=(n, 3), dtype=np.int32)
                    record = xyz, ids, norm, uv, ix
                    for sign in (-1., 1.):
                        m = np.eye(4, dtype=np.float32)
                        m[0, 0], m[1, 1], m[2, 2] = sign*2, 0.5, 1.5
                        m[:3, :3] += rng.uniform(-0.125, 0.125, size=(3, 3)).astype(np.float32)
                        # Include the final partial SIMD tile for both arrays.
                        ids[-1], ix[-1, 0] = len(xyz)-1, len(ids)-1
                        m[:3, 3] = [3, 1, -2]
                        ref.append(corners(record, m).tobytes())
                        batch.submit(record, ix, m, np.linalg.inv(m[:3, :3]), sign < 0)
            f.seek(0)
            self.assertEqual(f.read(), b"".join(ref))

    def test_invalid_indices_and_nan_rejected(self):
        for vid, face, x in [(1, 0, 0), (0, -1, 0), (0, 0, np.nan)]:
            a = np.array([[x, 0, 1]], np.float32)
            record = (a, np.array([vid], np.int32), a, None)
            with tempfile.TemporaryFile(dir="target") as f, self.assertRaises(ValueError):
                with bulk_mesh.Batch(f, dict(write_ms=0)) as batch:
                    batch.submit(record, np.array([[face, 0, 0]], np.int32),
                                 np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), False)
