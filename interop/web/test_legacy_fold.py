"""What legacy.py's fold makes of Transparent and Emission sides:
blender -b --factory-startup --python-exit-code 1 --python interop/web/test_legacy_fold.py"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from legacy import modernize  # noqa: E402


def fold(tree):
    """The Principled a material folds into. tree: (kind, inputs) or ("Mix", factor, a, b) or ("Add", a, b)."""
    mat = bpy.data.materials.new("m")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    def build(t):
        if t[0] in ("Mix", "Add"):
            n = nt.nodes.new(f"ShaderNode{t[0]}Shader")
            subs = t[2:] if t[0] == "Mix" else t[1:]
            if t[0] == "Mix":
                n.inputs[0].default_value = t[1]
            for s, i in zip(subs, [i for i in n.inputs if i.type == "SHADER"]):
                nt.links.new(build(s).outputs[0], i)
            return n
        n = nt.nodes.new("ShaderNode" + t[0])
        for k, v in t[1].items():
            n.inputs[k].default_value = v
        return n

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(build(tree).outputs[0], out.inputs["Surface"])
    assert modernize(mat)
    return out.inputs["Surface"].links[0].from_node


def value(p, name):
    """What an input comes to, through the Mix nodes the fold makes."""
    def read(s):
        if not s.links:
            v = s.default_value
            return tuple(v)[:3] if hasattr(v, "__len__") else (v,) * 3
        n = s.links[0].from_node
        assert n.bl_idname == "ShaderNodeMix", n.bl_idname
        a, b = (n.inputs[6], n.inputs[7]) if n.data_type == "RGBA" else (n.inputs[2], n.inputs[3])
        f = read(n.inputs[0])[0]
        if n.data_type == "RGBA" and n.blend_type == "ADD":
            return tuple(x + f * y for x, y in zip(read(a), read(b)))
        return tuple(x + (y - x) * f for x, y in zip(read(a), read(b)))
    return read(p.inputs[name])


def near(p, name, want):
    got = value(p, name)
    want = want if isinstance(want, tuple) else (want,) * 3
    assert all(abs(x - y) < 2e-3 for x, y in zip(got, want)), (name, got, want)


def light(p):
    return tuple(c * s for c, s in zip(value(p, "Emission Color"), value(p, "Emission Strength")))


T = ("BsdfTransparent", {})
RED = ("BsdfDiffuse", {"Color": (0.8, 0.1, 0.1, 1)})
GLOSS = ("BsdfAnisotropic", {"Color": (0.9, 0.96, 1, 1), "Roughness": 0.04})
WHITE = ("BsdfAnisotropic", {"Color": (0.8, 0.8, 0.8, 1), "Roughness": 0.04})  # a highlight layer, not a metal
GLOW = ("Emission", {"Color": (0.78, 0.88, 1, 1), "Strength": 1.65})

# A cut-out cloth keeps its colour: Transparent only takes from the alpha, on either side of the Mix Shader.
for t in (("Mix", 0.3, T, RED), ("Mix", 0.7, RED, T)):
    p = fold(t)
    near(p, "Alpha", 0.3)
    near(p, "Base Color", (0.8, 0.1, 0.1))
    near(p, "Roughness", 1.0)

# A pane that is a little mirror and mostly nothing.
p = fold(("Mix", 0.2, T, GLOSS))
near(p, "Alpha", 0.2)
near(p, "Base Color", (0.9, 0.96, 1))
near(p, "Metallic", 1.0)
near(p, "Roughness", 0.04)
near(fold(("Mix", 0.2, T, WHITE)), "Alpha", 0.2)
near(fold(("Mix", 0.2, T, WHITE)), "Metallic", 1.0)

# Rain After Midnight's streaks: 55% light and 45% mirror, on a tenth of the surface.
p = fold(("Mix", 0.095, T, ("Mix", 0.45, GLOW, GLOSS)))
near(p, "Alpha", 0.095)
near(p, "Base Color", (0.405, 0.432, 0.45))
near(p, "Metallic", 1.0)
near(p, "Roughness", 0.04)
near(p, "Emission Strength", 1.65 * 0.55)
near(p, "Emission Color", (0.78, 0.88, 1))

# Under the Ice's bubbles: the light is added to the mirror, whole.
p = fold(("Mix", 0.5, T, ("Add", GLOSS, GLOW)))
near(p, "Alpha", 0.5)
near(p, "Base Color", (0.9, 0.96, 1))
near(p, "Emission Strength", 1.65)
near(p, "Emission Color", (0.78, 0.88, 1))

# Light mixed into paint takes its part of the paint's colour and none of its roughness.
p = fold(("Mix", 0.25, RED, GLOW))
near(p, "Base Color", (0.6, 0.075, 0.075))
near(p, "Roughness", 1.0)
assert all(abs(a - b * 0.25 * 1.65) < 2e-3 for a, b in zip(light(p), (0.78, 0.88, 1)))

# As before: a highlight over paint stays paint, bare Glossy is a metal, two paints mix.
p = fold(("Mix", 0.1, RED, WHITE))
near(p, "Base Color", (0.8, 0.1, 0.1))
near(p, "Metallic", 0.0)
near(p, "Roughness", 0.04)
near(fold(WHITE), "Metallic", 1.0)
near(fold(("Mix", 0.5, RED, ("BsdfDiffuse", {"Color": (0, 0.5, 0.1, 1)}))), "Base Color", (0.4, 0.3, 0.1))
print("legacy fold ok")
