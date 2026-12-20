import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from height_fields import (
    Product,
    finish,
    image_bytes,
    linked,
    pack,
    pack_tangent,
    pixels,
    plan,
    product_pixels,
    resolve_blue,
    shrink,
    stage,
    stage_product,
)
from PIL import Image


class HeightFields(unittest.TestCase):
    @staticmethod
    def socket(src=None, output=None, value=0):
        links = (
            [SimpleNamespace(from_node=src, from_socket=SimpleNamespace(name=output))]
            if src
            else []
        )
        return SimpleNamespace(is_linked=bool(links), links=links, default_value=value)

    @staticmethod
    def byte_image(data, space="sRGB"):
        data = np.asarray(data, "f")
        h, w = data.shape[:2]
        rgba = np.ones((h, w, 4), "f")
        rgba[:, :, :3] = data / 255
        return SimpleNamespace(
            depth=24,
            source="FILE",
            is_float=False,
            size=(w, h),
            colorspace_settings=SimpleNamespace(name=space),
            pixels=SimpleNamespace(
                foreach_get=lambda a: a.__setitem__(slice(None), rgba.ravel())
            ),
        )

    def test_encoded_mip_uses_pair_rounding_and_drops_odd_edge_before_flip(self):
        src = np.array(
            [[0, 0, 255], [0, 2, 255], [0, 255, 255], [255, 0, 255], [255, 255, 255]]
        )[:, :, None]
        im = self.byte_image(src)
        reduced = image_bytes(im, 2)
        self.assertEqual(reduced.shape, (2, 1, 3))
        np.testing.assert_array_equal(reduced[:, 0, 0], [128, 1])
        np.testing.assert_array_equal(image_bytes(im, None)[:, :, 0], src[::-1, :, 0])

    def test_native_product_preserves_grids_and_rejects_colored_masks(self):
        def feed(image):
            node = SimpleNamespace(
                type="TEX_IMAGE",
                mute=False,
                image=image,
                projection="FLAT",
                extension="REPEAT",
                interpolation="Linear",
                inputs={"Vector": self.socket()},
            )
            return self.socket(node, "Color")

        base = feed(self.byte_image([[[22, 15, 6], [209, 10, 9]]]))
        mask = feed(self.byte_image([[[10, 80, 0]]], "Non-Color"))
        mix = SimpleNamespace(
            type="MIX",
            mute=False,
            data_type="RGBA",
            blend_type="MULTIPLY",
            inputs=[self.socket(value=0.35), base, mask],
        )
        for s in mix.inputs:
            s.enabled = True
        socket = self.socket(mix, "Result")
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            self.assertIsNone(stage_product(out, 1, 2, socket, 2048))
            self.assertFalse(list(out.iterdir()))
            mask.links[0].from_node.image = self.byte_image([[[51] * 3]], "Non-Color")
            self.assertEqual(stage_product(out, 1, 2, socket, 2048), 0.35)
            rec = {"base_tile": 1, "multiplier_tile": 2}
            finish(out, {"mat": rec, "shadow": rec.copy()})
            with Image.open(out / "map1.png") as a, Image.open(out / "map2.png") as b:
                self.assertEqual(a.size, (2, 1))
                self.assertEqual(b.size, (1, 1))
                self.assertEqual(a.getpixel((0, 0)), (22, 15, 6))
                self.assertEqual(b.getpixel((0, 0)), (51, 51, 51))

    def test_bump_only_mapped_image(self):
        # The image name doesn't determine semantics. A Color wired into
        # Height is luminance, even when the source looks like a normal map.
        class Reroute:
            mute, type = False, "REROUTE"

        wire = Reroute()
        mapping = SimpleNamespace(type="MAPPING", mute=False)
        wire.inputs = [self.socket(mapping, "Vector")]
        buf = np.array([0.6, 0.2, 0.9, 1], dtype="f")
        im = SimpleNamespace(
            is_float=False,
            depth=24,
            source="FILE",
            size=(1, 1),
            colorspace_settings=SimpleNamespace(name="Non-Color"),
            pixels=SimpleNamespace(
                foreach_get=lambda a: a.__setitem__(slice(None), buf)
            ),
        )
        tex = SimpleNamespace(
            type="TEX_IMAGE",
            mute=False,
            image=im,
            interpolation="Linear",
            extension="REPEAT",
            projection="FLAT",
            inputs={"Vector": self.socket(wire)},
        )
        bump = SimpleNamespace(
            type="BUMP",
            mute=False,
            invert=True,
            inputs={
                "Strength": self.socket(value=0.1),
                "Distance": self.socket(value=1),
                "Filter Width": self.socket(value=1),
                "Normal": self.socket(),
                "Height": self.socket(tex, "Color"),
            },
        )
        bsdf = SimpleNamespace(
            type="BSDF_PRINCIPLED",
            mute=False,
            inputs={"Normal": self.socket(bump, "Normal")},
        )
        output = SimpleNamespace(
            inputs={"Surface": self.socket(bsdf, "BSDF"), "Displacement": self.socket()}
        )
        mat = SimpleNamespace(
            displacement_method="BUMP",
            cycles=SimpleNamespace(use_bump_map_correction=True),
            node_tree=SimpleNamespace(get_output_node=lambda _: output),
        )
        self.assertIsNone(plan(mat, None))
        self.assertIsNone(plan(mat, 0))
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            params = stage(folder, 0, plan(mat, 5))
            self.assertEqual(params, [0.1, -1.0, 0.0, 2])
            finish(folder, {"case": {"normal_tile": 0, "height_field": params}})
            with Image.open(folder / "map0.png") as png:
                fields = np.asarray(png).view(">u2").astype("f") / 65535
            np.testing.assert_allclose(
                fields[0, 0], [buf[:3] @ [0.2126, 0.7152, 0.0722], 0], atol=1 / 65535
            )
        output.inputs["Displacement"] = self.socket(tex, "Color")
        self.assertIsNone(plan(mat, 5))
        wire.inputs = [self.socket(wire)]
        self.assertIsNone(linked(self.socket(wire), "MAPPING", "Vector"))

    def test_no_geometry_displacement_or_disabled_masking(self):
        mat = SimpleNamespace(displacement_method="DISPLACEMENT")
        self.assertIsNone(plan(mat, 1))
        mat.displacement_method = "BUMP"
        mat.cycles = SimpleNamespace(use_bump_map_correction=False)
        self.assertIsNone(plan(mat, 1))

    def test_shared_blue_displacement_and_modulated_bump(self):
        def node(kind, **params):
            return SimpleNamespace(type=kind, mute=False, **params)

        def texture(im):
            return node(
                "TEX_IMAGE", image=im, projection="FLAT", extension="REPEAT",
                interpolation="Linear", inputs={"Vector": self.socket()},
            )

        source = texture(self.byte_image([[[255, 0, 64], [0, 255, 128]]]))
        sep = node("SEPARATE_COLOR", mode="RGB", inputs=[self.socket(source, "Color")])
        displacement = node(
            "MATH", operation="MULTIPLY", use_clamp=False,
            inputs=[self.socket(value=0.05), self.socket(sep, "Blue")],
        )
        mask = texture(self.byte_image([[[0] * 3, [255] * 3, [255] * 3, [255] * 3]], "Non-Color"))
        stops = [SimpleNamespace(position=i, color=(i, i, i, 1)) for i in (0, 1)]
        ramp = node(
            "VALTORGB", inputs=[self.socket(mask, "Color")],
            color_ramp=SimpleNamespace(interpolation="LINEAR", color_mode="RGB", elements=stops),
        )
        mix = node(
            "MIX", blend_type="MULTIPLY", data_type="RGBA",
            inputs=[self.socket(value=0.5), self.socket(sep, "Blue"), self.socket(ramp, "Color")],
        )
        for v in mix.inputs:
            v.enabled = True
        bump = node(
            "BUMP", invert=False,
            inputs={"Strength": self.socket(value=0.2), "Distance": self.socket(value=1),
                    "Filter Width": self.socket(value=1), "Normal": self.socket(),
                    "Height": self.socket(mix, "Result")},
        )
        bsdf = node("BSDF_PRINCIPLED", inputs={"Normal": self.socket(bump, "Normal")})
        output = node("OUTPUT_MATERIAL", inputs={
            "Surface": self.socket(bsdf, "BSDF"),
            "Displacement": self.socket(displacement, "Value"),
        })
        mat = SimpleNamespace(
            displacement_method="BUMP", cycles=SimpleNamespace(use_bump_map_correction=True),
            node_tree=SimpleNamespace(get_output_node=lambda _: output),
        )
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            fields = plan(mat, None)
            self.assertIsNotNone(fields)
            self.assertEqual(stage(folder, 9, fields), [0.2, 1, 0.05, 2])
            xy = np.load(folder / "field9.npy").view(">u2").astype("f") / 65535
            blue = pixels(source.image, 2)
            np.testing.assert_allclose(xy[:, :, 1], blue, atol=1 / 65535)
            np.testing.assert_allclose(xy[:, :, 0], blue * [[0.75, 1]], atol=1 / 65535)
            self.assertIsNone(stage(folder, 10, fields, limit=1))
            self.assertFalse((folder / "field10.npy").exists())
        mix.inputs[0].default_value = 1.2
        self.assertIsNone(plan(mat, None))
        mix.inputs[0].default_value = 0.5
        mask.image.colorspace_settings.name = "sRGB"
        self.assertIsNone(plan(mat, None))
        mask.image.colorspace_settings.name = "Non-Color"
        stops[0].position = 0.1
        self.assertIsNone(plan(mat, None))
        stops[0].position = 0
        mix.inputs[1].links[0].from_socket.name = "Red"
        self.assertIsNone(plan(mat, None))

    def test_tangent_height_is_independent_of_rgb(self):
        u = np.arange(256, dtype="f").reshape(16, 16) / 255
        h = np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4)
        rgb = np.stack([u, 1 - u, u * 0 + 1], axis=2)
        packed = pack_tangent(rgb, h)
        np.testing.assert_array_equal(packed[:, :, :3], np.rint(255 * rgb))
        np.testing.assert_array_equal(packed[:, :, 3], np.arange(256).reshape(16, 16))
        with self.assertRaises(ValueError):
            pack_tangent(rgb, h[:-1])
        with self.assertRaises(ValueError):
            pack_tangent(rgb, np.full_like(h, np.nan))
        # Linear light reduction happens before re-encoding a smaller field.
        np.testing.assert_allclose(shrink(h, 8)[0, 0], h[:2, :2].mean())
        self.assertEqual(shrink(rgb, 4).shape, (4, 4, 3))

    def test_mix_before_luminance_and_wrap(self):
        def make(data):
            rgba = np.array(data, "f")
            return SimpleNamespace(
                size=(len(data), 1),
                pixels=SimpleNamespace(
                    foreach_get=lambda dst: dst.__setitem__(slice(None), rgba.ravel())
                ),
                colorspace_settings=SimpleNamespace(name="Non-Color"),
            )

        a = make([[1, 0, 0, 1], [0, 1, 0, 1]])
        b = make([[0, 1, 0, 1]] * 4)
        # The first footprint straddles the seam. At factor 1 only the
        # green component survives, not the product of two luminances.
        x = product_pixels(a, Product(b, 1.0), None)
        np.testing.assert_allclose(
            x, [[0.25 * 0.7152, 0.25 * 0.7152, 0.75 * 0.7152, 0.75 * 0.7152]], rtol=1e-6
        )

    def test_nested_mix_reuses_only_an_identical_unscaled_base(self):
        a = self.byte_image([[[36] * 3, [122] * 3]], "Non-Color")
        base = self.byte_image([[[45, 60, 255]], [[23, 0, 0]], [[32, 10, 124]]])
        other = self.byte_image([[[45, 60, 21]]])
        for target, repeat, encoded, expected in [
            (base, None, True, 5),
            (other, None, True, 1),
            (base, 2, True, 1),
            (base, None, False, 1),
        ]:
            with tempfile.TemporaryDirectory() as p:
                folder = Path(p)
                delayed = {}
                args = ([0.2, 1, 1, 1], a, base, a)
                params = stage(folder, 4, args, 2, pending_blue=delayed)
                self.assertEqual(list(delayed), [4])
                self.assertFalse((folder / "field4-blue.npy").exists())
                mat = dict(normal_tile=4, height_field=params, base_tile=0,
                           encoded_base=encoded, normal_repeat=repeat)
                resolve_blue(folder, mat, delayed[4], target)
                self.assertEqual(params[3], expected)
                finish(folder, {"A": mat, "shadow": mat.copy()})
                self.assertFalse(list(folder.glob("*.npy")))
                with Image.open(folder / "map4.png") as im:
                    fields = np.asarray(im).view(">u2").astype("f") / 65535.0
                np.testing.assert_allclose(fields[..., 1], pixels(a, 2), atol=1 / 65535)
                if expected == 5:
                    np.testing.assert_allclose(fields[..., 0], pixels(a), atol=1 / 65535)
                else:
                    self.assertGreater(np.max(abs(fields[..., 0] - pixels(a))), 0.1)

    def test_nested_mix_shared_tile(self):
        a = np.array([[0.5, 0.2], [0.4, 0.1]], "f")
        with tempfile.TemporaryDirectory() as p:
            folder = Path(p)
            np.save(folder / "field5.npy", pack(a, 1 - a))
            np.save(folder / "field5-blue.npy", np.array([[0.8]], "f"))
            mat = dict(normal_tile=5, height_field=[0.2, 1.0, 1.0, 1])
            finish(folder, {"A": mat, "A shadow": mat.copy()})
            self.assertFalse(list(folder.glob("*.npy")))
            with Image.open(folder / "map5.png") as im:
                fields = np.asarray(im).view(">u2").astype("f") / 65535.0
            np.testing.assert_allclose(
                fields[..., 0], (0.8 + a) * 0.5, atol=1.0 / 65535
            )
            np.testing.assert_allclose(fields[..., 1], 1 - a, atol=1.0 / 65535)

    def test_y_and_transfer(self):
        rgb = np.array([[0.5, 0.4, 0.1, 1], [1, 0.5, 0.25, 1]], "f")
        source = SimpleNamespace(
            size=[1, 2],
            pixels=SimpleNamespace(
                foreach_get=lambda out: out.__setitem__(slice(None), rgb.ravel())
            ),
            colorspace_settings=SimpleNamespace(name="sRGB"),
        )
        np.testing.assert_allclose(
            pixels(source, 2)[:, 0], [0.0508761, 0.0100228], atol=1e-6
        )
        source.colorspace_settings.name = "Non-Color"
        np.testing.assert_allclose(pixels(source, 2)[:, 0], [0.25, 0.1])

    def test_height_storage(self):
        a = np.array([[0.0, 0.5], [0.001, 1.0]])
        b = np.array([[1.0, 0.49998], [0.5049, 0.66]])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            np.save(folder / "field7.npy", pack(a, b))
            finish(
                folder, {"case": dict(normal_tile=7, height_field=[0.2, 1, 0.05, 2])}
            )
            self.assertFalse((folder / "field7.npy").exists())
            with Image.open(folder / "map7.png") as im:
                rgba = np.array(im, "f") / 255.0
            # Use the same packed-channel arithmetic as Metal.
            out = (256 * rgba[:, :, ::2] + rgba[:, :, 1::2]) / 257
            np.testing.assert_allclose(out, np.stack([a, b], axis=2), atol=1 / 65535)

    def test_invalid(self):
        a = np.ones((2, 2))
        for other in [a[:1], a * 1.1, a * np.nan, -a]:
            with self.assertRaises(ValueError):
                pack(a, other)
