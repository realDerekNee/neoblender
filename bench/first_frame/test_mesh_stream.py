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
            for cls, name in [(Stream, "stream"), (Batch, "ordinary")]:
                with (folder/name).open("w+b") as f, cls(f, {"write_ms": 0.}, False) as batch:
                    if cls is Stream:
                        batch.MAX_PENDING_TRIANGLES = 110
                        batch.single_pass(folder)
                    for item in items:
                        batch.submit(*item)
                    if cls is Stream:
                        self.assertTrue(batch.ahead)
                        self.assertTrue(batch.pending)
            raw = (folder/"ordinary").read_bytes()
            self.assertTrue((folder/"stream").read_bytes() == raw)
            points = np.frombuffer(raw, np.float32).reshape(-1, 8)[:, :3]
            self.assertEqual(points.tobytes(), (folder/"positions.raw").read_bytes())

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
            for cls, name in [(Stream, "stream"), (Batch, "ordinary")]:
                stats = {"write_ms": 0.}
                with (folder/name).open("w+b") as f, cls(f, stats, False) as batch:
                    if cls is Stream:
                        batch.single_pass(folder)
                    batch.submit(record, loops, matrix, matrix[:3, :3].copy(), True)
                if cls is Stream:
                    self.assertEqual((stats["position_tasks"], stats["corner_tasks"]), (3, 3))
            raw = (folder/"ordinary").read_bytes()
            self.assertTrue((folder/"stream").read_bytes() == raw)
            points = np.frombuffer(raw, np.float32).reshape(-1, 8)[:, :3]
            self.assertTrue(points.tobytes() == (folder/"positions.raw").read_bytes())
