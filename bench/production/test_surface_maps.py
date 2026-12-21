import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from height_fields import finish, pack
from PIL import Image
from surface_maps import (
    assign_frames,
    associated_rgba,
    box_frame,
    box_height,
    box_tangent_uv,
    box_uv,
    box_weights,
    color_gain,
    constant_color,
    displaced_points,
    generated_sheet,
    metal_frame,
    native,
    plane_coords,
    quadratic_emitter,
    split_sheets,
    srgb,
    stage_plane,
    static_uv,
    texture_repeat,
)


class SurfaceMaps(unittest.TestCase):
    def test_generated_tangent_uses_texspace_and_normal_matrix(self):
        # Mirrored, non-uniform instance. The two directions should differ.
        world = np.array([[0, 3, 0, 5], [2, 0, 0, -1], [0, 0, 4, 9], [0, 0, 0, 1]], "d")
        center = np.array([2., -3., 1.])
        size = np.array([3., 1., 2.])
        rows = np.array(metal_frame(world, center, size, 0.7, 0.25))
        np.testing.assert_allclose(rows[3], [0.7, 0, 1, 0], atol=1e-12)
        for point in ([1., 3., 2.], [-2., 1., 3.], center):
            x, y, _ = (point - center) / (2 * size)
            expected = np.linalg.solve(world[:3, :3].T, [-y, x, 0])
            np.testing.assert_allclose(rows[:3] @ world @ [*point, 1], expected, atol=1e-12)
        self.assertIsNone(metal_frame(world, center, [0., 1., 2.], 0.7, 0.25))

    def test_generated_tangents_share_maps_across_instances(self):
        state = dict(roughness_tile=5, facing_table=[[1, 0, 0, 1]])
        table = {"m": state}
        a = metal_frame(np.eye(4), [0]*3, [1]*3, 0.7, 0.25)
        b = metal_frame(np.eye(4), [1]*3, [1]*3, 0.7, 0.25)
        blocks = [["m", 4], ["m", 6], ["m", 8]]
        assign_frames(blocks, table, {"m": {}}, {0: a, 1: b, 2: b}, field="metal_frame")
        self.assertEqual(len(table), 2)
        self.assertEqual(blocks[1][0], blocks[2][0])
        self.assertEqual(table["m"]["metal_frame"], a)
        clone = table[blocks[1][0]]
        self.assertEqual(clone["metal_frame"], b)
        self.assertEqual(clone["roughness_tile"], 5)
        self.assertIs(state["facing_table"], clone["facing_table"])

    def test_quadratic_emitter_is_not_an_area_mean(self):
        p = ([-1, -1, 0], [1, 1, 0])
        z = quadratic_emitter(p, [2, 2, 1], [0, 0, 0], 5)
        np.testing.assert_array_equal(z[2, 2], [255] * 3)
        np.testing.assert_array_equal(z[2, 0], [srgb(0.6**2)] * 3)
        np.testing.assert_array_equal(z, z[::-1, ::-1])
        shifted = quadratic_emitter(p, [1, 1, 1], [0, 0.8, 0], 5)
        np.testing.assert_array_equal(shifted[0, 2], [255] * 3)
        np.testing.assert_array_equal(shifted[-1, 2], [0] * 3)
        self.assertIsNone(quadratic_emitter(p, [1, 0, 1], [0, 0, 0], 5))
        self.assertIsNone(quadratic_emitter((p[0], [1, 1, 0.2]), [1] * 3, [0] * 3, 5))

    def test_color_gain_only_folds_a_constant_linear_hsv_value(self):
        inputs = {
            k: SimpleNamespace(default_value=v, is_linked=False)
            for k, v in [("Hue", 0.5), ("Saturation", 1.0), ("Fac", 1.0), ("Value", 4.0)]
        }
        inputs["Color"] = object()
        node = SimpleNamespace(type="HUE_SAT", inputs=inputs, mute=False)
        link = SimpleNamespace(from_node=node, from_socket=SimpleNamespace(name="Color"))
        socket = SimpleNamespace(is_linked=True, links=[link])
        self.assertEqual(color_gain(socket), (4, inputs["Color"]))
        for key in ("Hue", "Saturation", "Fac", "Value"):
            inputs[key].is_linked = True
            self.assertIsNone(color_gain(socket))
            inputs[key].is_linked = False
        inputs["Hue"].default_value = 0.6
        self.assertIsNone(color_gain(socket))

    def test_texture_mode_scales_inverse_uv_without_translating(self):
        def socket(*value):
            return SimpleNamespace(default_value=value, is_linked=False)

        inputs = dict(Location=socket(0, 0, 0), Rotation=socket(0, 0, 0), Scale=socket(0.1, 0.1, 1))
        node = SimpleNamespace(vector_type="TEXTURE", inputs=inputs)
        self.assertAlmostEqual(texture_repeat(node), 10.0)
        node.vector_type = "POINT"
        self.assertAlmostEqual(texture_repeat(node), 0.1)
        for scale in ((1, 2, 1), (0, 0, 1), (np.inf, np.inf, 1), (-1, -1, 1)):
            inputs["Scale"] = socket(*scale)
            self.assertIsNone(texture_repeat(node))
        inputs["Scale"] = socket(10, 10, 1)
        inputs["Location"] = socket(1, 0, 0)
        self.assertIsNone(texture_repeat(node))
        inputs["Location"] = socket(0, 0, 0)
        inputs["Scale"].is_linked = True
        self.assertIsNone(texture_repeat(node))

    def test_repeated_bump_keeps_original_texture_sizes(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            rec = dict(normal_tile=1, height_field=[0.2, 0.1, 10, 4])
            for k, size in enumerate([8, 8, 5]):
                native(out, rec, k, np.full((size, size, 3), 40 + k, np.uint8))
            finish(out, {"surface": rec})
            for k, size in enumerate([8, 8, 5]):
                with Image.open(out / f"map{k}.png") as im:
                    self.assertEqual(im.size, (size, size))
                    self.assertEqual(im.getpixel((0, 0)), (40 + k,) * 3)

    def test_box_without_uv_has_a_separate_tangent_chart(self):
        points = np.array([[[1, 0, 0], [0, 1, 0], [1, 0, 1]]], dtype="f")
        normals = np.broadcast_to([0, 0, 1], points.shape)
        record = dict(object_box=np.eye(3, 4), box_blend=0.25, normal_tile=0)
        uv = box_tangent_uv(record, points, normals, False)
        np.testing.assert_allclose(uv, [[[0, 0.5], [0.25, 0.5], [0, 0.75]]], atol=1e-6)
        record["object_box"] = np.eye(3, 4)[[1, 2, 0]] * 5
        np.testing.assert_array_equal(uv, box_tangent_uv(record, points, normals, False))
        self.assertIsNone(box_tangent_uv(record, points, normals, True))

    def test_box_longitude_seam_and_poles(self):
        points = np.array([[[-1, 0.01, 0], [-1, -0.01, 0], [-1, 0, 1]],
                           [[0, 0, 0], [0, 0, -1], [0, 0, 1]]], dtype="f")
        normals = np.broadcast_to([0, 0, 1], points.shape)
        record = dict(object_box=np.eye(3, 4), box_blend=0.25, normal_tile=2)
        uv = box_tangent_uv(record, points, normals, False)
        self.assertTrue(np.isfinite(uv).all())
        self.assertLess(np.ptp(uv[0, :, 0]), 0.004)
        del record["box_blend"]
        np.testing.assert_array_equal(
            box_tangent_uv(record, points, normals, True), box_uv(points, normals.sum(axis=1))
        )

    def test_plane_rejects_view_dependent_coordinates_without_replacing_tiles(self):
        tree = SimpleNamespace(
            nodes=[
                SimpleNamespace(
                    type="TEX_COORD",
                    mute=False,
                    object=None,
                    outputs=[SimpleNamespace(name="Camera", is_linked=True)],
                )
            ]
        )
        mat = SimpleNamespace(node_tree=tree)
        tiles = [(mat, "p", 0, "Color"), (mat, "p", 2, "Roughness")]
        source = list(tiles)
        rec = {"base_tile": 0, "roughness_tile": 1}
        self.assertIsNone(stage_plane(None, rec, tiles, None, None))
        self.assertEqual(tiles, source)
        self.assertEqual(rec, {"base_tile": 0, "roughness_tile": 1})

    def test_solidify_retains_distinct_generated_depths_and_side_material(self):
        blocks = [["prev", 6], ["material", 5]]
        planes = {}
        sheet = ((0, 0, -0.1), (2, 2, 0), (0, 0, 0), (1, 1, 1), 0.0)
        depth = np.array([[0] * 3, [0] * 3, [-0.1] * 3, [0, 0, -0.1], [0] * 3])
        split_sheets(blocks, depth, sheet, planes)
        self.assertEqual([b[1] for b in blocks], [6, 2, 1, 1, 1])
        self.assertEqual(len(planes), 2)
        for (_, layer), ranges in planes.items():
            for block in ranges:
                block[0] = plane_coords(layer)[1][1][2]
        self.assertEqual([b[0] for b in blocks], ["prev", 0.5, 0.45, "material", 0.5])

    def test_generated_requires_matching_vertices_in_every_layer(self):
        v = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        layers = np.vstack([v, v - [0, 0, 0.1]])
        ctx = ((0, 0, 0), (1, 1, 1))
        self.assertIsNotNone(generated_sheet(v, layers, *ctx))
        self.assertIsNone(generated_sheet(v, layers[:-1], *ctx))
        self.assertIsNone(generated_sheet(v, layers + [0, 0, 1], *ctx))
        layers[5, 0] += 0.01
        self.assertIsNone(generated_sheet(v, layers, *ctx))

    def test_generated_uses_original_texspace_not_solidified_depth(self):
        obj, gen = plane_coords(((-3, -1, -0.1), (3, 2, 0), (0, 1, 0), (3, 2, 1), 0.0))
        np.testing.assert_allclose(obj[1], [-3, -1, 0])
        np.testing.assert_allclose(gen[1], [0, 0, 0.5])
        np.testing.assert_allclose(gen[0] + gen[1], [1, 0.75, 0.5])

    def test_fold_only_uniform_attributes_common_to_all_instances(self):
        white = np.ones((3, 4), dtype="f")
        first = constant_color((), white)
        self.assertEqual(first, (1, 1, 1, 1))
        self.assertIsNone(constant_color(first, None))
        self.assertIsNone(constant_color(first, np.zeros_like(white)))
        white[1, 1] = 0.99
        self.assertIsNone(constant_color((), white))
        self.assertIsNone(constant_color(None, np.ones_like(white)))

    def test_box_interpolation_and_displacement(self):
        field = np.array([[0, 0.25], [0.5, 1]], "f")
        p = np.array([[0.25, 0.25, 0.75], [0.25, 1.25, -0.25]], "f")
        n = np.array([[1, 0, 0], [-1, 0, 0]], "f")
        np.testing.assert_allclose(box_height(field, p, n, 0.25), [0.5, 1.0])
        moved = displaced_points(p, n, (field, 1, 0, 0.25, 0.5, 0.1))
        np.testing.assert_allclose(moved[:, 0], [0.25, 0.2])
        self.assertEqual(p[1, 0], 0.25)
        np.testing.assert_allclose(box_weights(np.ones((1, 3)), 0.25), [[1 / 3] * 3])
        v = np.random.default_rng(3).normal(size=(256, 3))
        for blend in (0, 0.25, 1):
            weights = box_weights(v, blend)
            self.assertTrue(np.all(weights >= 0))
            np.testing.assert_allclose(weights.sum(1), 1)

    def test_cutout_filter_input(self):
        src = np.array([[[1.0, 0.5, 0, 0.25], [1, 0, 0, 0]]], "f")
        np.testing.assert_array_equal(
            associated_rgba(src, False), [[[64, 32, 0, 64], [0, 0, 0, 0]]]
        )
        premul = np.array([[[0.25, 0.125, 0, 0.25]]], "f")
        np.testing.assert_array_equal(
            associated_rgba(premul, True), [[[137, 99, 0, 64]]]
        )

    def test_box_transforms_are_instance_specific(self):
        m = np.array([[0, -3, 0, 5], [2, 0, 0, -1], [0, 0, 1, 3], [0, 0, 0, 1]], "d")
        mapping = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0]], "d")
        f = np.array(box_frame(m, mapping, 0.25))
        np.testing.assert_allclose(f[:3] @ m, mapping)
        self.assertEqual(f[3, 3], 0.25)
        np.testing.assert_allclose(f[3:, :3] @ [1, 0, 0], [0, -3, 0])
        a, b = f.tolist(), box_frame(np.eye(4), mapping, 0.25)
        blocks = [["m", 3], ["m", 4], ["m", 5]]
        table = {"m": {"base_tile": 5}}
        assign_frames(blocks, table, {"m": {}}, {0: a, 1: b, 2: b})
        self.assertEqual(len(table), 2)
        self.assertEqual(blocks[1][0], blocks[2][0])
        self.assertEqual(table[blocks[1][0]]["box_frame"], b)
        self.assertEqual(table["m"]["box_frame"], a)

    def test_box_handedness_and_unwrapped_corners(self):
        xyz = np.broadcast_to(
            np.array([[0.1, 0.3, 0.5], [0.2, 1.3, 0.6], [0.3, 2.3, 0.7]], "f"),
            (6, 3, 3),
        )
        normals = np.concatenate([np.eye(3), -np.eye(3)])
        projected = box_uv(xyz, normals)
        # +Z and -Z require the opposite convention to X.
        np.testing.assert_allclose(
            projected[:, 0],
            [[0.3, 0.5], [0.9, 0.5], [0.7, 0.1], [0.7, 0.5], [0.1, 0.5], [0.3, 0.1]],
            atol=1.0e-6,
        )
        np.testing.assert_allclose(projected[2, :, 0], [0.7, -0.3, -1.3], atol=1.0e-6)
        np.testing.assert_allclose(projected[5, :, 0], [0.3, 1.3, 2.3], atol=1.0e-6)

    def test_data_maps_survive_shared_slots(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            codes = np.arange(256, dtype=np.uint8).reshape(8, 32)
            rgb = np.repeat(codes[:, :, None], 3, axis=2)
            field = pack(codes / 255, np.zeros_like(codes))
            rec = {"normal_tile": 2, "height_field": [0.15, 0.1, 0.0, 2]}
            np.save(out / "field2.npy", field)
            native(out, rec, 5, rgb)
            finish(out, {"a": rec, "copy": dict(rec)})
            for idx, reference in [(2, field), (5, rgb)]:
                with Image.open(out / f"map{idx}.png") as im:
                    np.testing.assert_array_equal(im, reference)

    def test_display_curve_roundtrip(self):
        x = np.arange(256, dtype=np.float64) / 255
        linear = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
        np.testing.assert_array_equal(srgb(linear), np.arange(256))

    def test_camera_dependency_rejected(self):
        node = SimpleNamespace(type="TEX_COORD")
        link = SimpleNamespace(
            from_node=node, from_socket=SimpleNamespace(name="Camera")
        )
        self.assertIsNone(static_uv(SimpleNamespace(is_linked=True, links=[link])))


if __name__ == "__main__":
    unittest.main()
