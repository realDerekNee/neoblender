"""Host-side regression checks. These do not start Blender or use Metal."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from displacement import move
from node_graph import Compiler, Unsupported, pointiness


class CompilerTests(unittest.TestCase):
    def test_arithmetic_folds_before_cse(self):
        c = Compiler(None, {})
        a, b = c.literal(0.5), c.literal(0.125)
        self.assertEqual(c.emit("math", [a, b, c.zero], 0), c.literal(0.625))
        self.assertEqual(c.emit("math", [a, c.zero, b], 3), c.zero)
        self.assertEqual(c.emit("math", [a, b, c.zero], 131), c.one)
        self.assertEqual(c.emit("math", [a, b, c.zero], 0), c.emit("math", [b, a, c.zero], 0))
        reg = c.coord("Position")
        self.assertEqual(c.ops[c.emit("math", [reg, c.one, c.zero], 0)][0], "math")

    def test_fixed_requires_lossless_socket_mapping(self):
        c = Compiler(None, {})
        vals = [
            1,
            (0.22, 0.43, 0.71, 1),
            0,
            0.4,
            1.5,
            0.2,
            0.3,
            1,
            0.6,
            0.08,
            1.5,
            1,
            0,
            0,
            0.5,
            1,
            0.5,
            1,
            0,
            0,
            0,
            0,
            1.33,
            0,
            0,
            0,
            0,
            0,
        ]
        args = [c.literal(v) for v in vals]
        c.leaves = [[0, 1, args]]
        m = c.lower_fixed()
        self.assertEqual(m["base_color"], [0.22, 0.43, 0.71])
        self.assertEqual(m["clearcoat_roughness"], 0.08)
        for socket in (0, 2, 7, 10, 11, 12, 13, 16, 17, 18, 20, 21, 24, 25, 26, 27):
            old = args[socket]
            args[socket] = c.literal(0.123)
            self.assertIsNone(c.lower_fixed(), socket)
            args[socket] = old
        c.leaves[0][1] = 0
        self.assertIsNone(c.lower_fixed())

    def test_pointiness_welds_duplicate_edges(self):
        xyz = np.array([[0.0, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 0], [2, 2, 2]])
        normals = np.tile([0.0, 0, 1], (len(xyz), 1))
        edges = np.array([[0, 1], [1, 2], [2, 0], [3, 2], [0, 3]])
        np.testing.assert_allclose(pointiness(xyz, normals, edges), [0.5, 0.5, 0.5, 0.5, 0.0])

    def test_displaced_smooth_faces_have_equal_weight(self):
        # Two faces meeting at a right angle, different areas.
        ids = np.array([[0, 1, 2], [0, 3, 1]])
        xyz = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 5]])
        tri = np.zeros((2, 3, 8))
        tri[:, :, :3] = xyz[ids]
        tri[:, :, 5] = 1
        tri[:, 1, 4] = 0.1
        both = tri.copy()
        move(tri, ids, np.zeros((6, 3)))
        np.testing.assert_allclose(tri[0, 0, 3:6], [0, 2**-0.5, 2**-0.5])
        # BOTH displaces geometry but starts with the undisturbed smooth frame.
        original = both[:, :, 3:6].copy()
        move(both, ids, np.ones((6, 3)), keep_smooth=True)
        np.testing.assert_array_equal(original, both[:, :, 3:6])
        np.testing.assert_array_equal(both[:, :, :3], xyz[ids] + 1)

    def test_displaced_positions_and_normals(self):
        ids = np.array([[0, 1, 2], [0, 2, 3]])
        xyz = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        tri = np.zeros((2, 3, 8))
        tri[:, :, :3] = xyz[ids]
        tri[:, :, 5] = 1
        delta = np.zeros((6, 3))
        delta[0, 2], delta[3, 2] = 0.4, 0.2
        stats = move(tri, ids, delta)
        self.assertEqual(stats["vertices"], 1)
        self.assertEqual(stats["changed_faces"], 2)
        np.testing.assert_allclose(tri[:, 0, 2], [0.3, 0.3])
        np.testing.assert_allclose(np.linalg.norm(tri[:, :, 3:6], axis=2), 1.0)
        self.assertFalse(np.allclose(tri[0, :, 3:6], tri[1, :, 3:6]))
        before = tri.copy()
        delta[0, 2] = np.nan
        with self.assertRaises(Unsupported):
            move(tri, ids, delta)
        np.testing.assert_array_equal(before, tri)


if __name__ == "__main__":
    unittest.main()
