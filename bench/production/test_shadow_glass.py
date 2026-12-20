import unittest
from types import SimpleNamespace as B

from shadow_glass import shadow_curve


def node(kind, **fields):
    return B(type=kind, mute=False, inputs={}, **fields)


def constant(n, key, value):
    n.inputs[key] = B(is_linked=False, default_value=value, links=[])


def connect(n, key, other, output):
    link = B(from_node=other, from_socket=B(name=output))
    n.inputs[key] = B(is_linked=True, links=[link])


def group(output, name, socket):
    sink = node("GROUP_OUTPUT", is_active_output=True)
    connect(sink, name, output, socket)
    return node("GROUP", node_tree=B(nodes=[sink]))


class TestShadowCurve(unittest.TestCase):
    def setUp(self):
        geometry = node("NEW_GEOMETRY")
        self.dot = node("VECT_MATH", operation="DOT_PRODUCT")
        connect(self.dot, 0, geometry, "Normal")
        connect(self.dot, 1, geometry, "Incoming")
        self.ramp = node("VALTORGB", color_ramp=B(evaluate=lambda x: [x] * 3 + [1]))
        connect(self.ramp, 0, self.dot, "Value")
        inputs = node("GROUP_INPUT")
        self.multiply = node("MIX_RGB", blend_type="MULTIPLY", use_clamp=False)
        constant(self.multiply, 0, 1)
        connect(self.multiply, 1, self.ramp, "Color")
        connect(self.multiply, 2, inputs, "Intensity")
        tint = node("MIX_RGB", blend_type="MULTIPLY", use_clamp=False)
        constant(tint, 0, 0.5)
        connect(tint, 1, self.multiply, "Color")
        connect(tint, 2, inputs, "Color")
        nested = group(tint, "Color", "Color")
        outside = node("GROUP_INPUT")
        connect(nested, "Intensity", outside, "Caustics")
        connect(nested, "Color", outside, "Color")
        transparent = node("BSDF_TRANSPARENT")
        connect(transparent, "Color", nested, "Color")
        self.mix = node("MIX_SHADER")
        connect(self.mix, 0, node("LIGHT_PATH"), "Is Shadow Ray")
        connect(self.mix, 1, node("BSDF_GLASS"), "BSDF")
        connect(self.mix, 2, transparent, "BSDF")
        self.surface = group(self.mix, 0, "Shader")
        constant(self.surface, "Color", [0.5] * 3 + [1])
        constant(self.surface, "Caustics", 4.0)

    def test_shadow_gain_is_not_alpha(self):
        self.assertEqual(shadow_curve(self.surface), [3 * i / 256 for i in range(257)])

    def test_other_ray_and_wrong_socket_rejected(self):
        self.mix.inputs[0].links[0].from_socket.name = "Is Diffuse Ray"
        self.assertIsNone(shadow_curve(self.surface))
        self.mix.inputs[0].links[0].from_socket.name = "Is Shadow Ray"
        self.dot.inputs[0].links[0].from_socket.name = "True Normal"
        self.assertIsNone(shadow_curve(self.surface))

    def test_colored_transmission_needs_rgb(self):
        self.ramp.color_ramp.evaluate = lambda x: [1, x, x, 1]
        self.assertIsNone(shadow_curve(self.surface))

    def test_unsupported_links_and_clamps_fall_back(self):
        self.multiply.use_clamp = True
        self.assertIsNone(shadow_curve(self.surface))
        self.multiply.use_clamp = False
        connect(self.surface, "Caustics", node("VALUE"), "Value")
        self.assertIsNone(shadow_curve(self.surface))
        self.assertIsNone(shadow_curve(node("GROUP", node_tree=None)))


    def test_blender_5_rgba_mix(self):
        self.multiply.type = "MIX"
        self.multiply.data_type = "RGBA"
        self.multiply.clamp_result = False
        for i in (1, 2):
            self.multiply.inputs[i + 5] = self.multiply.inputs.pop(i)
        tint = self.mix.inputs[2].links[0].from_node.inputs["Color"].links[0].from_node
        outer = tint.node_tree.nodes[0].inputs["Color"].links[0].from_node
        outer.inputs[1].links[0].from_socket.name = "Result"
        self.assertEqual(shadow_curve(self.surface), [3 * i / 256 for i in range(257)])
        self.multiply.clamp_result = True
        self.assertIsNone(shadow_curve(self.surface))
        self.multiply.clamp_result = False
        self.multiply.data_type = "FLOAT"
        self.assertIsNone(shadow_curve(self.surface))

    def test_invalid_factor(self):
        self.multiply.inputs[0].default_value = 1.1
        self.assertIsNone(shadow_curve(self.surface))
