"""light_nodes.py on stand-ins for Blender's node trees (no Blender needed): python3 interop/web/test_light_nodes.py"""
import unittest

from light_nodes import blackbody, falloff_weight, light_shader


class Sock:
    def __init__(self, name, value=None, enabled=True):
        self.name, self.identifier, self.default_value, self.enabled, self.links = name, name, value, enabled, []

    @property
    def is_linked(self):
        return bool(self.links)


class Sockets(list):
    """Blender's socket collections: by index or by name."""

    def __getitem__(self, key):
        if isinstance(key, str):
            return next(s for s in self if s.name == key)
        return super().__getitem__(key)


class Link:
    def __init__(self, node, socket):
        self.from_node, self.from_socket = node, socket


class Node:
    def __init__(self, idname, inputs=(), outputs=("Out",), **props):
        self.bl_idname = idname
        self.inputs = Sockets(Sock(n, v) for n, v in inputs)
        self.outputs = Sockets(Sock(n) for n in outputs)
        self.is_active_output = True
        self.__dict__.update(props)

    def inp(self, name):
        return next(i for i in self.inputs if i.name == name)

    def out(self, name):
        return next(o for o in self.outputs if o.name == name)


def link(src, out, dst, inp):
    sock = dst.inp(inp) if isinstance(inp, str) else dst.inputs[inp]
    sock.links = [Link(src, src.out(out))]


class Tree:
    def __init__(self, *nodes):
        self.nodes = nodes


class Light:
    def __init__(self, tree=None):
        self.use_nodes, self.node_tree = tree is not None, tree


def emission(colour=(1, 1, 1, 1), strength=1.0):
    return Node("ShaderNodeEmission", [("Color", colour), ("Strength", strength)], ["Emission"])


def output():
    return Node("ShaderNodeOutputLight", [("Surface", None)], [])


class LightNodes(unittest.TestCase):
    def test_plain_light(self):
        self.assertEqual(light_shader(Light()), {"tint": [1.0, 1.0, 1.0], "strength": 1.0, "falloff": None, "notes": []})

    def test_blackbody_and_strength(self):
        # Classroom's sun: Emission of Blackbody 5800 K at strength 15.
        e, b, o = emission(strength=15.0), Node("ShaderNodeBlackbody", [("Temperature", 5800.0)], ["Color"]), output()
        link(b, "Color", e, "Color")
        link(e, "Emission", o, "Surface")
        r = light_shader(Light(Tree(o, e, b)))
        self.assertEqual(r["strength"], 15.0)
        self.assertEqual(r["tint"], blackbody(5800))
        self.assertAlmostEqual(0.2126 * r["tint"][0] + 0.7152 * r["tint"][1] + 0.0722 * r["tint"][2], 1.0, places=2)

    def test_light_falloff_quadratic(self):
        # Classroom's blackboard light: Light Falloff (Quadratic) strength 30 into the Emission strength.
        e, f, o = emission(), Node("ShaderNodeLightFalloff", [("Strength", 30.0), ("Smooth", 0.005)], ["Quadratic", "Linear", "Constant"]), output()
        link(f, "Quadratic", e, "Strength")
        link(e, "Emission", o, "Surface")
        r = light_shader(Light(Tree(o, e, f)))
        self.assertEqual((r["strength"], r["notes"]), (30.0, []))

    def test_ray_length_fade(self):
        # Monster Under the Bed's "Light controlled falloff": Mix(fac = MapRange smootherstep(RayLength / 2), Emission, nothing).
        e, o = emission(strength=12.0), output()
        path = Node("ShaderNodeLightPath", outputs=["Ray Length", "Is Camera Ray"])
        div = Node("ShaderNodeMath", [("Value", 0.0), ("Value", 2.0)], ["Value"], operation="DIVIDE", use_clamp=False)
        mr = Node(
            "ShaderNodeMapRange",
            [("Value", 0.0), ("From Min", 0.0), ("From Max", 1.0), ("To Min", 0.0), ("To Max", 1.0)],
            ["Result"],
            data_type="FLOAT",
            interpolation_type="SMOOTHERSTEP",
            clamp=True,
        )
        mix = Node("ShaderNodeMixShader", [("Fac", 0.5), ("Shader", None), ("Shader", None)], ["Shader"])
        link(path, "Ray Length", div, 0)
        link(div, "Value", mr, "Value")
        link(mr, "Result", mix, 0)
        link(e, "Emission", mix, 1)
        link(mix, "Shader", o, "Surface")
        r = light_shader(Light(Tree(o, e, path, div, mr, mix)))
        self.assertEqual(r["strength"], 12.0)
        self.assertEqual(r["falloff"], {"start": 0.0, "end": 2.0, "curve": "smootherstep", "from": 1.0, "to": 0.0})
        self.assertEqual([falloff_weight(r["falloff"], d) for d in (0.0, 1.0, 2.0, 5.0)], [1.0, 0.5, 0.0, 0.0])

    def test_constant_mix_and_unknown(self):
        e, o = emission(strength=4.0), output()
        mix = Node("ShaderNodeMixShader", [("Fac", 0.25), ("Shader", None), ("Shader", None)], ["Shader"])
        link(e, "Emission", mix, 2)
        link(mix, "Shader", o, "Surface")
        self.assertEqual(light_shader(Light(Tree(o, e, mix)))["strength"], 1.0)
        # A colour from a texture isn't carried over: noted, the light keeps its strength.
        e2, o2, tex = emission(strength=3.0), output(), Node("ShaderNodeTexNoise", outputs=["Color"])
        link(tex, "Color", e2, "Color")
        link(e2, "Emission", o2, "Surface")
        r = light_shader(Light(Tree(o2, e2, tex)))
        self.assertEqual((r["tint"], r["strength"]), ([1.0, 1.0, 1.0], 3.0))
        self.assertEqual(len(r["notes"]), 1)


if __name__ == "__main__":
    unittest.main()
