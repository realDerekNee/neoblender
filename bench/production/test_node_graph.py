"""Graph compilation invariants independent of Blender."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from node_graph import Compiler, Unsupported


class TestNodeGraph(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.graph = Compiler(self.out, {})

    def test_cse_and_shifted_inputs(self):
        a = self.graph.coord("UV")
        self.assertEqual(a, self.graph.coord("UV"))
        self.assertNotEqual(a, self.graph.coord("UV", 1))
        self.assertNotEqual(a, self.graph.coord("UV", 2))
        self.assertEqual(self.graph.needs, {"UV"})
        self.assertEqual(self.graph.literal([1, 1, 1, 1]), self.graph.one)

    def test_hard_register_limit(self):
        for i in range(2, 64):
            self.graph.literal(i)
        self.assertEqual(len(self.graph.ops), 64)
        self.assertEqual(self.graph.literal(42), 42)
        with self.assertRaises(Unsupported):
            self.graph.literal(64)

    def test_one_dimensional_white_noise_has_only_w(self):
        self.graph.instanced = True
        n = SimpleNamespace(
            mute=False,
            type="TEX_WHITE_NOISE",
            noise_dimensions="1D",
            inputs={"W": SimpleNamespace(is_linked=False, default_value=0.125)},
        )
        w = self.graph.literal(0.125)
        for name, mode in (("Value", 2), ("Color", 3)):
            i = self.graph.output(SimpleNamespace(node=n, name=name), 0)
            self.assertEqual(self.graph.ops[i], ["white", mode, [w], []])
        self.assertFalse(self.graph.needs)

    def test_instanced_hair_preserves_both_closures(self):
        self.graph.instanced = True
        defaults = {
            "Color": 0.67,
            "Tangent": 0.0,
            "RoughnessU": 0.21,
            "RoughnessV": 0.38,
            "Offset": -0.15,
        }
        sockets = {
            k: SimpleNamespace(is_linked=False, default_value=v)
            for k, v in defaults.items()
        }
        for kind in ("REFLECTION", "TRANSMISSION"):
            n = SimpleNamespace(mute=False, type="BSDF_HAIR", component=kind, inputs=sockets)
            self.graph.shader(n, self.graph.one)
        self.assertEqual([leaf[:2] for leaf in self.graph.leaves], [[14, 0], [14, 1]])
        for _, _, args in self.graph.leaves:
            self.assertEqual(args[1:6], [self.graph.literal(v) for v in defaults.values()])

    def test_chiang_color_keeps_coat_and_random_inputs(self):
        self.graph.instanced = True
        sockets = {
            k: SimpleNamespace(is_linked=False, default_value=v)
            for k, v in {
                "Color": 0.53, "Offset": 0.0, "IOR": 1.55, "Roughness": 0.23,
                "Radial Roughness": 0.8, "Coat": 0.17, "Random Roughness": 0.5, "Random": 0.0,
            }.items()
        }
        hair = SimpleNamespace(mute=False, type="BSDF_HAIR_PRINCIPLED",
                               model="CHIANG", parametrization="COLOR", inputs=sockets)
        self.graph.shader(hair, self.graph.one)
        kind, flags, args = self.graph.leaves[0]
        self.assertEqual((kind, flags), (15, 0))
        self.assertEqual(args[3:7], [self.graph.literal(v) for v in (0.23, 1.55, 0.8, 0.17)])
        self.assertEqual(args[8], self.graph.literal(0.5))
        self.assertEqual(self.graph.ops[args[9]][:2], ["strand", 5])
        sockets["Offset"].default_value = 0.2
        with self.assertRaises(Unsupported):
            self.graph.shader(hair, self.graph.one)
        hair.model = "HUANG"
        with self.assertRaises(Unsupported):
            self.graph.shader(hair, self.graph.one)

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
