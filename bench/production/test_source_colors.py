"""Material graph inputs retained exactly at the production capture boundary."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

import numpy as np

from surface_maps import exact_mix_color, stage_direct_uv


def link(kind, output, **options):
    node = NS(type=kind, mute=False, **options)
    return NS(enabled=True, is_linked=True, links=[NS(from_node=node, from_socket=NS(name=output))])


class SourceColorTests(unittest.TestCase):
    def test_mix_preserves_literal_precision_and_clamp_order(self):
        a = link("RGB", "Color", outputs=[NS(default_value=[0.75, 1, 0, 1])])
        b = NS(enabled=True, is_linked=False, default_value=[0.352, 0.24, 0.8, 1])
        factor = NS(enabled=True, is_linked=False, default_value=3.0)
        c = link("MIX", "Result", data_type="RGBA", blend_type="MIX", inputs=[factor, a, b],
                 clamp_factor=True, clamp_result=False)
        self.assertEqual(exact_mix_color(c), b.default_value[:3])
        n = c.links[0].from_node
        n.clamp_factor = False
        self.assertIsNone(exact_mix_color(c))
        n.clamp_result = True
        self.assertEqual(exact_mix_color(c), [0, 0, 1])
        factor.default_value = 0.5
        np.testing.assert_allclose(exact_mix_color(c), [0.551, 0.62, 0.4])
        factor.is_linked = True
        self.assertIsNone(exact_mix_color(c))
        factor.is_linked = False
        n.blend_type = "MULTIPLY"
        self.assertIsNone(exact_mix_color(c))
        n.blend_type = "MIX"
        a.links[0].from_node.type = "TEX_IMAGE"
        self.assertIsNone(exact_mix_color(c))

    def test_uv_image_keeps_original_grid_and_byte_space_mip(self):
        data = np.arange(6 * 4 * 4, dtype=np.float32) / 255
        image = NS(source="FILE", depth=24, alpha_mode="STRAIGHT", size=(6, 4), is_float=False,
                   colorspace_settings=NS(name="sRGB"), pixels=NS(foreach_get=lambda x: np.copyto(x, data)))
        vector = link("TEX_COORD", "UV")
        base = link("TEX_IMAGE", "Color", inputs={"Vector": vector}, image=image,
                    projection="FLAT", interpolation="Linear", extension="REPEAT")
        base.name = "Base Color"
        m = NS(node_tree=NS(nodes={"layer": NS(type="BSDF_PRINCIPLED", inputs=[base])}))
        with TemporaryDirectory() as temp:
            dest = Path(temp)
            tiles = [(m, "layer", 0, "Color")]
            rec = dict(base_tile=0, normal_tile=1)
            stage_direct_uv(dest, dict(rec, uv_repeat=2), tiles, None)
            self.assertFalse((dest / "native0.npy").exists())
            vector.links[0].from_socket.name = "Generated"
            stage_direct_uv(dest, rec, tiles, None)
            self.assertFalse((dest / "native0.npy").exists())
            vector.links[0].from_socket.name = "UV"
            stage_direct_uv(dest, rec, tiles, 4)
            self.assertEqual(tiles[0][3], "Native")
            self.assertTrue(rec["encoded_base"])
            self.assertEqual(rec["native_tiles"], [0])
            raw = np.load(dest / "native0.npy", allow_pickle=False)
            self.assertEqual(raw.shape, (2, 3, 3))
            np.testing.assert_array_equal(raw[1, 0], [14, 15, 16])
