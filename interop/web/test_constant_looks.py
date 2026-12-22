"""constant_looks.py on stand-ins for Blender's nodes (no Blender needed): python3 interop/web/test_constant_looks.py"""
import unittest

from constant_looks import EMISSION, PRINCIPLED, constant_glow, factor


class Sock:
    def __init__(self, value, linked=False):
        self.default_value, self.links = value, [object()] if linked else []


class Node:
    def __init__(self, kind, **inputs):
        self.bl_idname, self.inputs = kind, {k.replace("_", " "): v for k, v in inputs.items()}


ORANGE = (1.0, 0.4, 0.1, 1.0)


class ConstantGlow(unittest.TestCase):
    def test_emission_node(self):
        self.assertEqual(constant_glow(Node(EMISSION, Color=Sock(ORANGE), Strength=Sock(5.0))), (5.0, 2.0, 0.5))

    def test_principled(self):
        n = Node(PRINCIPLED, Emission_Color=Sock(ORANGE), Emission_Strength=Sock(2.0))
        self.assertEqual(constant_glow(n), (2.0, 0.8, 0.2))

    def test_dark_principled_does_not_glow(self):
        self.assertIsNone(constant_glow(Node(PRINCIPLED, Emission_Color=Sock(ORANGE), Emission_Strength=Sock(0.0))))

    def test_a_texture_or_a_fade_needs_the_page(self):
        self.assertIsNone(constant_glow(Node(EMISSION, Color=Sock(ORANGE, True), Strength=Sock(5.0))))
        self.assertIsNone(constant_glow(Node(EMISSION, Color=Sock(ORANGE), Strength=Sock(5.0, True))))

    def test_mixed_shaders_and_none(self):
        self.assertIsNone(constant_glow(Node("ShaderNodeMixShader")))
        self.assertIsNone(constant_glow(None))

    def test_factor(self):
        colour, k = factor((5.0, 2.0, 0.5))
        self.assertEqual((colour, k), ((1.0, 0.4, 0.1), 5.0))


if __name__ == "__main__":
    unittest.main()
