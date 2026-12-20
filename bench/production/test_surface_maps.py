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
    box_uv,
    box_weights,
    constant_color,
    displaced_points,
    native,
    srgb,
    static_uv,
)


class SurfaceMaps(unittest.TestCase):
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
