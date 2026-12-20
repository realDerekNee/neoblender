"""Graph compilation invariants independent of Blender."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from node_graph import Compiler, Unsupported, corner_uv, island_roots, strand_offsets


class TestNodeGraph(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.graph = Compiler(self.out, {})

    def test_ordered_islands_keep_actual_root_and_separate_coincident_vertices(self):
        edges = np.array([[3, 1], [0, 2], [1, 2], [4, 5], [2, 0]], dtype=np.int32)
        np.testing.assert_array_equal(island_roots(7, edges), [3, 3, 3, 3, 4, 4, 6])
        np.testing.assert_array_equal(island_roots(3, []), [0, 1, 2])

    def test_particle_id_does_not_alias_object_id(self):
        for name, mode in [
            ("Random", 15),
            ("ObjectNormal", 16),
            ("ParticleRandom", 17),
            ("ParticleIndex", 18),
        ]:
            self.assertEqual(self.graph.ops[self.graph.coord(name)][1], mode)

    def test_cse_and_shifted_inputs(self):
        a = self.graph.coord("UV")
        self.assertEqual(a, self.graph.coord("UV"))
        self.assertNotEqual(a, self.graph.coord("UV", 1))
        self.assertNotEqual(a, self.graph.coord("UV", 2))
        self.assertEqual(self.graph.needs, {"UV"})
        self.assertEqual(self.graph.literal([1, 1, 1, 1]), self.graph.one)

    def test_evaluated_uv_corner_count(self):
        def read(coll, name, width):
            return name, len(coll), width

        layer = SimpleNamespace(uv=[0, 1, 2], data=[])
        self.assertEqual(corner_uv(layer, 3, read), ("vector", 3, 2))
        self.assertIsNone(corner_uv(layer, 4, read))
        self.assertIsNone(corner_uv(None, 3, read))
        self.assertEqual(corner_uv(SimpleNamespace(data=[0, 1, 2]), 3, read), ("uv", 3, 2))

    def test_evaluated_curve_sentinel_and_offsets(self):
        hair = SimpleNamespace(name="comb", curves=[], points=[], curve_offset_data=[0])
        self.assertIsNone(strand_offsets(hair, self.fail))
        hair.curves = range(2)
        hair.points = range(6)
        with self.assertRaisesRegex(ValueError, "curve count"):
            strand_offsets(hair, self.fail)

        def read(collection, field, width, dtype):
            self.assertEqual((field, width), ("value", 1))
            return np.array(collection, dtype=dtype).reshape(-1, width)

        hair.curve_offset_data = [0, 3, 6]
        np.testing.assert_array_equal(strand_offsets(hair, read), [0, 3, 6])
        hair.curve_offset_data = [0, 3, 7]
        with self.assertRaisesRegex(ValueError, "curve offsets"):
            strand_offsets(hair, read)

    def test_hard_register_limit(self):
        for i in range(2, 64):
            self.graph.literal(i)
        self.assertEqual(len(self.graph.ops), 64)
        self.assertEqual(self.graph.literal(42), 42)
        with self.assertRaises(Unsupported):
            self.graph.literal(64)

    @patch.dict("os.environ", NB_PACK_IMAGES="0")
    def test_byte_image_shared_across_programs(self):
        def pixels(a):
            a[:] = [1, 0.25, 0, 0.5]

        im = SimpleNamespace(
            source="FILE",
            colorspace_settings=SimpleNamespace(name="sRGB"),
            size=(1, 1),
            as_pointer=lambda: 12,
            pixels=SimpleNamespace(foreach_get=pixels),
            alpha_mode="STRAIGHT",
            is_float=False,
        )
        node = SimpleNamespace(
            image=im,
            extension="REPEAT",
            interpolation="Linear",
            projection="FLAT",
            projection_blend=0,
            outputs={"Alpha": SimpleNamespace(is_linked=True)},
        )
        shared = Compiler(self.out, self.graph.images)
        for graph, alpha in [(self.graph, 0), (shared, 1)]:
            i = graph.image(node, graph.coord("UV"), alpha)
            op = graph.ops[i]
            self.assertEqual(op[1], 96 + 16 * alpha)
            self.assertEqual(op[3][0], [0, 1, 1, 0])
        self.assertEqual(len(self.graph.images), 1)
        np.testing.assert_allclose(np.fromfile(self.out / "node0.rgba", "<f4"), [128 / 255, 32 / 255, 0, 0.5])
        with patch.dict("os.environ", NB_PACK_IMAGES="1"):
            packed = Compiler(self.out, {})
            op = packed.ops[packed.image(node, packed.coord("UV"), 0)]
            self.assertEqual(op[0], "image8")
            buf = np.fromfile(self.out / "node0.rgba", np.uint8)
            self.assertEqual(len(buf), 16)
            np.testing.assert_array_equal(buf[:4], [128, 32, 0, 128])
            self.assertFalse(buf[4:].any())
        im.source = "TILED"
        with self.assertRaises(Unsupported):
            self.graph.image(node, self.graph.zero, 0)
