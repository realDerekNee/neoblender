"""Fast-path equivalence and reasons to keep evaluating the lighting graph."""

from types import SimpleNamespace as Obj
import unittest

from packed_world import packed_world_hdr


def fixed(value):
    return Obj(is_linked=False, default_value=value)


def connected(node, name):
    link = Obj(from_node=node, from_socket=Obj(name=name), is_muted=False, is_valid=True)
    return Obj(is_linked=True, links=[link])


class PackedWorldTest(unittest.TestCase):
    def setUp(self):
        self.data = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 4 +X 8\n" + bytes(8 * 4 * 4)
        self.image = Obj(
            source="FILE", file_format="HDR", colorspace_settings=Obj(name="Linear Rec.709"),
            size=(8, 4), is_dirty=False, is_multiview=False, packed_files=[None],
            packed_file=Obj(size=len(self.data), data=self.data),
        )
        coords = Obj(type="TEX_COORD", mute=False)
        self.mapping = Obj(type="MAPPING", mute=False, vector_type="POINT", inputs={
            "Vector": connected(coords, "Generated"), "Location": fixed((0,) * 3),
            "Rotation": fixed((0,) * 3), "Scale": fixed((1,) * 3),
        })
        self.tex = Obj(
            type="TEX_ENVIRONMENT", mute=False, image=self.image, projection="EQUIRECTANGULAR",
            interpolation="Linear", inputs={"Vector": connected(self.mapping, "Vector")},
        )
        self.bg = Obj(type="BACKGROUND", mute=False, inputs={
            "Color": connected(self.tex, "Color"), "Strength": fixed(1.0),
        })

    def test_identity(self):
        self.assertEqual(packed_world_hdr(self.bg), self.data)
        self.tex.inputs["Vector"] = fixed(None)
        self.assertEqual(packed_world_hdr(self.bg), self.data)

    def test_evaluated_graph(self):
        for obj, field, value in (
            (self.mapping.inputs["Rotation"], "default_value", (0, 0, 0.01)),
            (self.mapping.inputs["Scale"], "is_linked", True),
            (self.mapping.inputs["Vector"].links[0].from_socket, "name", "Object"),
            (self.bg.inputs["Color"].links[0].from_socket, "name", "Alpha"),
            (self.bg.inputs["Strength"], "default_value", 2.0),
            (self.tex, "interpolation", "Closest"), (self.tex, "mute", True),
            (self.image, "is_dirty", True), (self.image, "size", (2048, 1024)),
            (self.image.colorspace_settings, "name", "sRGB"),
            (self.image.packed_file, "data", self.data.replace(b"-Y", b"+Y")),
        ):
            with self.subTest(field=field):
                original = getattr(obj, field)
                setattr(obj, field, value)
                self.assertIsNone(packed_world_hdr(self.bg))
                setattr(obj, field, original)
