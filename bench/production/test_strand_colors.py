import unittest
from types import SimpleNamespace

from strand_colors import strand_colors


class Node:
    def __init__(self, kind, **kwargs):
        self.type = kind
        self.mute = False
        self.__dict__.update(kwargs)


def socket(value=None, source=None, output=None):
    links = []
    if source is not None:
        links.append(
            SimpleNamespace(from_node=source, from_socket=SimpleNamespace(name=output))
        )
    return SimpleNamespace(
        is_linked=bool(links), links=links, enabled=True, default_value=value
    )


def link(source, output):
    return socket(source=source, output=output)


def mix(op, fac, a, b):
    return link(
        Node("MIX", inputs=[fac, a, b], data_type="RGBA", blend_type=op), "Result"
    )


def ramp(factor):
    cb = SimpleNamespace(
        color_mode="RGB", interpolation="B_SPLINE", evaluate=lambda x: [x, x, x, 1]
    )
    return link(Node("VALTORGB", inputs=[factor], color_ramp=cb), "Color")


class StrandColors(unittest.TestCase):
    def setUp(self):
        self.root = Node(
            "ATTRIBUTE",
            attribute_name="surface_uv_coordinate",
            attribute_type="GEOMETRY",
        )
        self.info = Node("HAIR_INFO")
        self.noise = Node(
            "TEX_NOISE",
            noise_dimensions="3D",
            noise_type="FBM",
            normalize=True,
            inputs={
                "Vector": link(self.root, "Vector"),
                "Scale": socket(4.0),
                "Detail": socket(1.5),
                "Roughness": socket(0.5),
                "Lacunarity": socket(2.0),
                "Distortion": socket(0.0),
            },
        )
        y = link(Node("SEPXYZ", inputs=[link(self.root, "Vector")]), "Y")
        self.intercept = link(self.info, "Intercept")
        gradient = mix(
            "MIX", self.intercept, socket([0, 0, 0, 1]), socket([1, 1, 1, 1])
        )
        reroute = link(Node("REROUTE", inputs=[link(self.info, "Intercept")]), "Output")
        blend = mix("MIX", socket(0.3), ramp(reroute), ramp(link(self.noise, "Factor")))
        tint = mix("SOFT_LIGHT", socket(1), blend, ramp(y))
        self.graph = mix("SOFT_LIGHT", socket(0.6), gradient, tint)

    def test_ramp_endpoints_and_root_noise(self):
        p = strand_colors(self.graph)
        self.assertEqual(p["noise"], [4, 1.5, 0.5, 2])
        self.assertEqual(p["gradient"], [[0, 0, 0], [1, 1, 1]])
        self.assertEqual(p["factors"], [0.3, 0.6])
        for table in p["ramps"]:
            self.assertEqual(len(table), 257)
            self.assertEqual(table[0], [0] * 3)
            self.assertEqual(table[128], [0.5] * 3)
            self.assertEqual(table[256], [1] * 3)

    def test_reject_different_parameters(self):
        self.noise.inputs["Distortion"].default_value = 1
        self.assertIsNone(strand_colors(self.graph))
        self.noise.inputs["Distortion"].default_value = 0
        self.root.attribute_name = "tangent"
        self.assertIsNone(strand_colors(self.graph))
        self.root.attribute_name = "surface_uv_coordinate"
        self.intercept.links[0].from_socket.name = "Random"
        self.assertIsNone(strand_colors(self.graph))
