"""Native helper tests. Build with sh bench/first_frame/build_mesh.sh on Apple Silicon."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bulk_mesh import Batch
from mesh_stream import Stream


@unittest.skipUnless((Path(__file__).resolve().parents[2]/"target/release/libnbmesh.dylib").is_file(),
                     "requires the local bulk mesh helper")
class TestStream(unittest.TestCase):
    def test_single_walk_keeps_inverse_uv_and_tail_rounding(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rng = np.random.default_rng(777)
            items = []
            for i in range(80):
                n = 3*(i%5+1)
                inds = np.arange(n, dtype=np.int32)
                xyz, normals, uv = (rng.random((n, c), np.float32) for c in (3, 3, 2))
                record = xyz, inds, normals, uv, [(0, inds.reshape((-1, 3)))]
                m = np.eye(4, dtype=np.float32)
                m[0, 0] = -0.5 if i%2 else 2
                m[1, 3] = i
                items.append((record, record[-1][0][1], m, np.linalg.inv(m[:3, :3]), bool(i%2),
                              rng.random((n, 2), np.float32) if i%3 else None))
            for cls, name in [(Stream, "stream"), (Stream, "native"), (Batch, "ordinary")]:
                with (folder/name).open("w+b") as f, cls(f, {"write_ms": 0.}, False) as batch:
                    if cls is Stream:
                        batch.MAX_PENDING_TRIANGLES = 110
                        batch.single_pass(folder)
                        if name == "native":
                            batch.native_lanes()
                    for item in items:
                        batch.submit(*item)
                    if name == "stream":
                        self.assertTrue(batch.ahead)
                        self.assertTrue(batch.pending)
            raw = (folder/"ordinary").read_bytes()
            self.assertTrue((folder/"stream").read_bytes() == raw)
            self.assertTrue((folder/"native").read_bytes() == raw)
            points = np.frombuffer(raw, np.float32).reshape(-1, 8)[:, :3]
            self.assertEqual(points.tobytes(), (folder/"positions.raw").read_bytes())

    def test_native_draw_instances_and_cancellation(self):
        # Repeated pointers with a new translation and winding on each draw.
        record = (np.eye(3, dtype=np.float32), np.arange(3, dtype=np.int32),
                  np.eye(3, dtype=np.float32), None, [])
        loop = np.arange(3, dtype=np.int32).reshape(1, 3)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            for cancel in (False, True):
                with (folder/"attr").open("w+b") as f:
                    def emit():
                        with Stream(f, {"write_ms": 0.}, False) as batch:
                            batch.single_pass(folder)
                            batch.native_lanes()
                            for i in range(96):
                                m = np.eye(4, dtype=np.float32)
                                m[0, 3] = i
                                _, inv = batch.transform(m)
                                batch.submit(record, loop, m, inv, i % 2 == 1)
                            self.assertEqual(len(batch.templates), 1)
                            self.assertEqual(len(batch.transforms), 1)
                            if cancel:
                                raise ValueError("cancel graph")
                    if cancel:
                        with self.assertRaisesRegex(ValueError, "cancel graph"):
                            emit()
                    else:
                        emit()
                    # Cancellation also drains all *submitted* draws.
                    out = np.fromfile(folder/"attr", "f").reshape(-1, 3, 8)
                    self.assertEqual(len(out), 96)
                    for i, values in enumerate(out):
                        xyz = record[0] if i % 2 == 0 else record[0][::-1]
                        np.testing.assert_array_equal(values[:, :3], xyz + [i, 0, 0])
                    self.assertEqual(out[:, :, :3].tobytes(), (folder/"positions.raw").read_bytes())

    def test_native_prefix_exposes_only_completed_ranges(self):
        from contextlib import redirect_stdout
        from io import StringIO
        record = (np.eye(3, dtype=np.float32), np.arange(3, dtype=np.int32),
                  np.eye(3, dtype=np.float32), None, [])
        loops = np.tile(np.array([[0, 1, 2]], np.int32), (16384, 1))
        stats = {"write_ms": 0.}
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as output:
            folder = Path(tmp)
            with (folder/"attr").open("w+b") as f, Stream(f, stats, False) as batch:
                batch.single_pass(folder)
                batch.native_lanes()
                for i in range(12):
                    batch.submit(record, loops, np.eye(4, dtype=np.float32), record[0], False)
                batch.drain(1)
                batch.submit(record, loops, np.eye(4, dtype=np.float32), record[0], False)
                n = stats["prefix_triangles"]
                self.assertTrue(98304 <= n <= 12 * 16384)
                self.assertIn(f"MESH_PREFIX {n}\n", output.getvalue())
                points = np.fromfile(folder/"attr", "f", n * 24).reshape(n, 3, 8)[:, :, :3]
                self.assertEqual(points.tobytes(), (folder/"positions.raw").read_bytes()[:n * 36])
            self.assertTrue((folder/"attr").stat().st_size == 13 * 16384 * 96)

    def test_native_invalid_indices_fail_closed(self):
        record = (np.eye(3, dtype=np.float32), np.arange(3, dtype=np.int32),
                  np.eye(3, dtype=np.float32), None, [])
        bad = np.array([[0, 1, 3]], np.int32)
        with TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "native stream failed"):
            folder = Path(temp)
            with (folder/"attr").open("w+b") as f, Stream(f, {"write_ms": 0.}, False) as batch:
                batch.single_pass(folder)
                batch.native_lanes()
                batch.submit(record, bad, np.eye(4, dtype=np.float32), record[0], False)

    def test_dense_patch_and_traditional_batch_have_identical_bytes(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            rng = np.random.default_rng(77)
            for n in (2, 9628, 65536, 65537):
                indices = np.arange(n*3, dtype=np.int32)
                loops = indices.reshape(-1, 3)
                points = rng.random((len(indices), 3), np.float32)
                record = points, indices, points, None, [(0, loops)]
                for patch in (False, True):
                    stats = {"write_ms": 0.}
                    with (folder/str(patch)).open("w+b") as f, Batch(f, stats, False, patch=patch) as batch:
                        batch.submit(record, loops, np.eye(4, dtype=np.float32), np.eye(3, dtype=np.float32), True)
                self.assertTrue((folder/"True").read_bytes() == (folder/"False").read_bytes())

    def test_one_large_draw_can_cross_multiple_worker_boundaries(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            n = 65539
            rng = np.random.default_rng(912)
            corners = np.arange(3*n, dtype=np.int32)
            loops = corners.reshape((-1, 3))
            xyz, normals, uv = (rng.random((len(corners), c), np.float32) for c in (3, 3, 2))
            record = xyz, corners, normals, uv, [(0, loops)]
            matrix = np.eye(4, dtype=np.float32)
            for cls, name in [(Stream, "stream"), (Stream, "native"), (Batch, "ordinary")]:
                stats = {"write_ms": 0.}
                with (folder/name).open("w+b") as f, cls(f, stats, False) as batch:
                    if cls is Stream:
                        batch.single_pass(folder)
                        if name == "native":
                            batch.native_lanes()
                    batch.submit(record, loops, matrix, matrix[:3, :3].copy(), True)
                if cls is Stream:
                    self.assertEqual((stats["position_tasks"], stats["corner_tasks"]), (3, 3))
            raw = (folder/"ordinary").read_bytes()
            self.assertTrue((folder/"stream").read_bytes() == raw)
            self.assertTrue((folder/"native").read_bytes() == raw)
            points = np.frombuffer(raw, np.float32).reshape(-1, 8)[:, :3]
            self.assertTrue(points.tobytes() == (folder/"positions.raw").read_bytes())
