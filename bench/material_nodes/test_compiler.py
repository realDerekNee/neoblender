"""Host-side regression checks. These do not start Blender or use Metal."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from displacement import move
from node_graph import Compiler, Unsupported, pointiness


class CompilerTests(unittest.TestCase):
    def test_wave_phase_preserves_operands_and_register_limit(self):
        for phase in (0, 1, 0.52):
            for n in (14, 40, 64):
                c = Compiler(None, {})
                w = c.emit("wave", [c.zero, c.one, c.zero, c.one, c.one, c.one, c.literal(phase)])
                follower = c.emit("scalar", [w])
                c.leaves = [[0, 1, [c.zero, w, follower, c.one]]]
                while len(c.ops) < n:
                    c.literal(len(c.ops) + 2)
                c.stabilize_wave_phases()
                extra = int(phase in (0, 1) and n < 40)
                self.assertEqual(len(c.ops), n + extra)
                i = w + extra
                self.assertEqual(c.leaves[0][2], [0, i, i + 1, 1])
                self.assertEqual(c.ops[i + 1][2], [i])
                self.assertEqual(c.ops[i][2][:6], [0, 1, 0, 1, 1, 1])
                value = c.ops[c.ops[i][2][6]]
                self.assertEqual(value[1], extra)
                self.assertEqual(value[3][0][0], phase)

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

    def test_volume_emission_routes_by_output_socket(self):
        class Sockets(list):
            def __getitem__(self, key):
                if key == "Displacement":
                    return SimpleNamespace(is_linked=False)
                return super().__getitem__(key)

        def build(surface, volume, spatial=False):
            c = Compiler(None, {})
            shader = object()
            sockets = Sockets(
                SimpleNamespace(is_linked=linked, links=[SimpleNamespace(from_node=shader)])
                for linked in [surface, volume]
            )
            output = SimpleNamespace(
                type="OUTPUT_MATERIAL", is_active_output=True, target="CYCLES", inputs=sockets
            )
            color = c.literal((0.2, 0.3, 0.7, 1))
            strength = c.coord("Position") if spatial else c.emit("path", [], 0)
            args = [c.zero] * 28
            args[0], args[1], args[24] = c.one, color, strength
            c.meta.update(emission=[0.2, 0.3, 0.7], emission_strength=1)
            c.shader_link = lambda *_: c.leaves.append([7, 0, args])
            result = c.compile(shader, SimpleNamespace(node_tree=SimpleNamespace(nodes=[output])))
            return c, result, args, color, strength

        c, result, args, color, strength = build(False, True)
        self.assertEqual(c.leaves[0][0], 13)
        self.assertEqual((args[23], args[24]), (color, strength))
        self.assertEqual((args[1], args[3]), (c.zero, c.zero))
        self.assertTrue(result["node_transparent"])
        self.assertNotIn("emission", result)
        self.assertNotIn("emission_strength", result)
        c, result, args, color, strength = build(True, False)
        self.assertEqual(c.leaves[0][0], 7)
        self.assertEqual((args[1], args[24]), (color, strength))
        self.assertIn("emission", result)
        with self.assertRaisesRegex(Unsupported, "mixed volume"):
            build(True, True)
        with self.assertRaisesRegex(Unsupported, "nonuniform volume emission"):
            build(False, True, True)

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
