"""facing.py on real node trees: blender -b --factory-startup --python-exit-code 1 -P interop/web/test_facing_glass.py"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from facing import COS, curve, fresnel  # noqa: E402


def glass(factor, clear_first=True, glow=None, shadow=False):
    """Transparent and Glossy mixed by what `factor(nodes, links)` gives; `shadow` puts Is Shadow Ray around it."""
    m = bpy.data.materials.new("glass")
    m.use_nodes = True
    nodes, links = m.node_tree.nodes, m.node_tree.links
    nodes.clear()
    clear, gloss, mix = (nodes.new(f"ShaderNode{n}") for n in ("BsdfTransparent", "BsdfGlossy", "MixShader"))
    mirror = gloss.outputs[0]
    if glow:
        em, add = nodes.new("ShaderNodeEmission"), nodes.new("ShaderNodeAddShader")
        em.inputs["Color"].default_value, em.inputs["Strength"].default_value = (*glow[0], 1), glow[1]
        links.new(mirror, add.inputs[0])
        links.new(em.outputs[0], add.inputs[1])
        mirror = add.outputs[0]
    a, b = (clear.outputs[0], mirror) if clear_first else (mirror, clear.outputs[0])
    links.new(factor(nodes, links), mix.inputs[0])
    links.new(a, mix.inputs[1])
    links.new(b, mix.inputs[2])
    last = mix
    if shadow:
        path, last = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMixShader")
        links.new(path.outputs["Is Shadow Ray"], last.inputs[0])
        links.new(mix.outputs[0], last.inputs[1])
        links.new(clear.outputs[0], last.inputs[2])
    links.new(last.outputs[0], nodes.new("ShaderNodeOutputMaterial").inputs["Surface"])
    return m


def layer(out, blend):
    def f(nodes, links):
        n = nodes.new("ShaderNodeLayerWeight")
        n.inputs["Blend"].default_value = blend
        return n.outputs[out]
    return f


def scaled(nodes, links):
    f, m = nodes.new("ShaderNodeFresnel"), nodes.new("ShaderNodeMath")
    f.inputs["IOR"].default_value, m.operation = 1.45, "MULTIPLY"
    m.inputs[1].default_value = 0.5
    links.new(f.outputs[0], m.inputs[0])
    return m.outputs[0]


def shape(c):
    return c["from"] + (c["to"] - c["from"]) * (1 - COS ** c.get("power", 1)) ** c.get("bend", 1)


# The shop window: Facing with a blend of 0.1, clear for shadows.
c = curve(glass(layer("Facing", 0.1), shadow=True))
assert c["from"] == 0 and np.abs(shape(c) - (1 - COS ** 0.2)).max() < 0.02, c
# A blend above a half bends the other way; the mirror may come first and is then what is left of the factor.
c = curve(glass(layer("Facing", 0.8)))
assert np.abs(shape(c) - (1 - COS ** 2.5)).max() < 0.02, c
assert curve(glass(layer("Facing", 0.8), clear_first=False)) is None  # opaque head on, clear at a slant: not glass
# A Fresnel through a Math node, near enough; the light of a bubble's mirror comes along.
c = curve(glass(scaled, glow=((0.36, 0.88, 1.0), 0.5)))
assert np.sqrt(np.mean((shape(c) - 0.5 * fresnel(COS, 1.45)) ** 2)) < 0.02 and c["emission"] == [0.18, 0.44, 0.5], c


def outside(nodes, links):
    g, one, m = nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
    one.operation, m.operation, one.inputs[0].default_value = "SUBTRACT", "MULTIPLY", 1.0
    links.new(g.outputs["Backfacing"], one.inputs[1])
    links.new(one.outputs[0], m.inputs[0])
    links.new(layer("Facing", 0.5)(nodes, links), m.inputs[1])
    return m.outputs[0]


# Times 1 - Backfacing: a crystal that reflects from its outside only.
assert curve(glass(outside)).get("front") and "front" not in curve(glass(layer("Facing", 0.5)))


def noise(nodes, links):
    n, m, w = nodes.new("ShaderNodeTexNoise"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeLayerWeight")
    links.new(n.outputs[0], m.inputs[0])
    links.new(w.outputs["Facing"], m.inputs[1])
    return m.outputs[0]


# A texture has its say: left to the bake. So is a mix that knows no angle.
assert curve(glass(noise)) is None
assert curve(glass(lambda nodes, links: nodes.new("ShaderNodeValue").outputs[0])) is None
m = bpy.data.materials.new("plain")
m.use_nodes = True
assert curve(m) is None
# Principled's own Alpha.
p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
m.node_tree.links.new(layer("Facing", 0.5)(m.node_tree.nodes, m.node_tree.links), p.inputs["Alpha"])
assert np.abs(shape(curve(m)) - (1 - COS)).max() < 0.02
print("facing ok")
