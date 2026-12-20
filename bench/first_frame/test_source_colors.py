from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "production"))
from source_colors import rgb_shape, source_image


class DirectColors(unittest.TestCase):
    def test_eligible_header(self):
        def header(w=1024, h=512, bits=8, fmt=2):
            return b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" + struct.pack(">IIBBxxx", w, h, bits, fmt)
        self.assertEqual(rgb_shape(header()), (1024, 512))
        for value in (b"", header(0), header(2049), header(h=3000), header(bits=16),
                      header(fmt=3), header(fmt=6), header()[:-1], header()[:-1] + b"\1"):
            self.assertIsNone(rgb_shape(value))

    def test_untransformed_external_color_link_only(self):
        image = SimpleNamespace(source="FILE", packed_file=None, is_dirty=False, library=None,
                                colorspace_settings=SimpleNamespace(name="sRGB"))
        node = SimpleNamespace(type="TEX_IMAGE", mute=False, image=image, projection="FLAT",
                               inputs={"Vector": SimpleNamespace(is_linked=False)},
                               extension="REPEAT", interpolation="Linear")
        output = SimpleNamespace(name="Color")
        socket = SimpleNamespace(is_linked=True, links=[SimpleNamespace(from_node=node, from_socket=output)])
        self.assertIs(source_image(socket), image)
        for obj, key, wrong in [(output, "name", "Alpha"), (node, "mute", True), (node, "type", "RGB"),
                               (node, "extension", "MIRROR"), (node, "projection", "BOX"),
                               (node, "interpolation", "Closest"), (node.inputs["Vector"], "is_linked", True),
                               (image, "is_dirty", True), (image, "packed_file", object()),
                               (image, "library", object()), (image.colorspace_settings, "name", "Non-Color")]:
            original = getattr(obj, key)
            setattr(obj, key, wrong)
            self.assertIsNone(source_image(socket))
            setattr(obj, key, original)
        self.assertIs(source_image(socket), image)
