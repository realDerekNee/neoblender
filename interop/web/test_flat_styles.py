"""flat_styles.py on a small material: blender -b --factory-startup --python-exit-code 1 --python interop/web/test_flat_styles.py"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flat_styles import (CULL, SCREEN_AO, Lit, Occlusion, Unlit, explicit_emission, for_eevee,  # noqa: E402
                         reads_shader, sky_light, take_off_shell)

mat = bpy.data.materials.new("graded")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
new = nt.nodes.new
out, mix, clear, path, ramp, read, white = (new("ShaderNode" + k) for k in (
    "OutputMaterial", "MixShader", "BsdfTransparent", "LightPath", "ValToRGB", "ShaderToRGB", "BsdfDiffuse"))
white.inputs["Color"].default_value = (0.5, 0.25, 1, 1)
nt.links.new(white.outputs[0], read.inputs[0])
nt.links.new(read.outputs["Color"], ramp.inputs[0])
nt.links.new(path.outputs["Is Shadow Ray"], mix.inputs[0])
nt.links.new(ramp.outputs["Color"], mix.inputs[1])  # a colour in a shader socket
nt.links.new(clear.outputs[0], mix.inputs[2])
nt.links.new(mix.outputs[0], out.inputs["Surface"])


def shape():
    return sorted((l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.identifier) for l in nt.links)


assert reads_shader(mat)
assert explicit_emission(mat) == 1 and explicit_emission(mat) == 0
assert mix.inputs[1].links[0].from_node.bl_idname == "ShaderNodeEmission"
before, count = shape(), len(nt.nodes)

plain = Unlit([mat], 1.0)
top = out.inputs["Surface"].links[0].from_node
assert top.bl_idname == "ShaderNodeMixShader" and top is not mix
assert top.inputs[0].links[0].from_node.bl_idname == "ShaderNodeLightPath"  # still lets shadow rays through
assert [i.links[0].from_node.bl_idname for i in top.inputs[1:]] == ["ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTransparent"]
plain.restore()
assert shape() == before and len(nt.nodes) == count

lit = Lit([mat, mat], bpy.data.images.new("light", 4, 4, float_buffer=True), "atlas")
times = ramp.inputs[0].links[0].from_node
assert times.blend_type == "MULTIPLY" and times.inputs[6].links[0].from_node.bl_idname == "ShaderNodeTexImage"
assert [round(v, 2) for v in times.inputs[7].default_value] == [0.5, 0.25, 1, 1]
lit.restore()
assert shape() == before and len(nt.nodes) == count

# EEVEE's own output wins, and back faces go where the material says so, their shadows staying.
cycles = new("ShaderNodeOutputMaterial")
cycles.target, out.target = "CYCLES", "EEVEE"
assert not for_eevee(mat) and shape() == before
assert [n for n in nt.nodes if n.bl_idname == "ShaderNodeOutputMaterial"] == [out] and out.target == "ALL"
mat.use_backface_culling = True
assert for_eevee(mat)
top = out.inputs["Surface"].links[0].from_node
assert top.inputs[1].links[0].from_node == mix and top.inputs[2].links[0].from_node.name == CULL

# A culled face shades the floor below it, unless its shadow is culled too and its back is to the sun.
sc = bpy.context.scene
for o in list(sc.objects):
    bpy.data.objects.remove(o)
sc.render.engine, sc.cycles.device, sc.cycles.samples, sc.world = "CYCLES", "CPU", 4, None
shell = bpy.data.materials.new("shell")
shell.use_nodes = shell.use_backface_culling = True
assert for_eevee(shell)
bpy.ops.object.light_add(type="SUN", location=(0, 0, 5))
bpy.context.object.data.energy = 3.14159
bpy.ops.mesh.primitive_plane_add(size=4, rotation=(3.14159265, 0, 0))
over = bpy.context.object
over.data.materials.append(shell)
bpy.ops.mesh.primitive_plane_add(size=1)
floor, paper = bpy.context.object, bpy.data.materials.new("paper")
paper.use_nodes = True
page = paper.node_tree.nodes.new("ShaderNodeTexImage")
page.image = bpy.data.images.new("page", 8, 8, float_buffer=True)
paper.node_tree.nodes.active = page
floor.data.materials.append(paper)


def light():
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT"}, margin=0)
    return round(sum(page.image.pixels[0::4]) / 64, 2)


over.location.z = 1
assert light() == 0
see_through = bpy.data.materials.new("no shadow")
see_through.use_nodes = see_through.use_backface_culling = see_through.use_backface_culling_shadow = True
assert for_eevee(see_through)
over.data.materials[0] = see_through
assert light() == 1
over.rotation_euler.x = 0
assert light() == 0
over.data.materials[0] = shell
assert light() == 0

# Ambient Occlusion measured once, then answered from the picture, leaves the material as it was.
nt = paper.node_tree
nt.nodes.clear()
page, ao, ramp, glow, out = (nt.nodes.new("ShaderNode" + k) for k in (
    "TexImage", "AmbientOcclusion", "ValToRGB", "Emission", "OutputMaterial"))
page.image, nt.nodes.active = bpy.data.images["page"], page
ao.inputs["Color"].default_value, ao.inputs["Distance"].default_value = (1, 0.5, 0.25, 1), 3
nt.links.new(ao.outputs["AO"], ramp.inputs[0])
nt.links.new(ao.outputs["Color"], glow.inputs["Color"])
nt.links.new(ramp.outputs["Alpha"], glow.inputs["Strength"])
nt.links.new(glow.outputs[0], out.inputs[0])
before, count = shape(), len(nt.nodes)


def baked():
    nt.nodes.active = page
    bpy.ops.object.bake(type="EMIT", margin=0)
    return np.array(page.image.pixels[:]).reshape(-1, 4).mean(0)[:3]


import numpy as np  # noqa: E402

over.location.z = 0.01
assert baked().max() < 0.05  # what Cycles says under the shell
measure = Occlusion([paper, shell])
measure.show()
assert np.allclose(baked(), 1 - SCREEN_AO, atol=0.02)  # nothing gets through, at EEVEE's strength
measure.restore()
over.hide_render = True
assert measure.mats == [paper]
measure.show()
assert (baked() > 0.95).all()
measure.restore()
assert shape() == before and len(nt.nodes) == count
seen = bpy.data.images.new("seen", 8, 8, float_buffer=True)
seen.pixels[:] = page.image.pixels[:]
over.hide_render = False
measure.answer(seen, "UVMap")
assert np.allclose(baked(), (1, 0.5, 0.25), atol=0.05), baked()
measure.restore()
assert shape() == before and len(nt.nodes) == count

# A sheet lit through from behind, half of it glowing: Gaku's parasol.
over.hide_render = True
sun = next(o for o in sc.objects if o.type == "LIGHT")
nt.nodes.clear()
page, thin, own, half, read, glow, out = (nt.nodes.new("ShaderNode" + k) for k in (
    "TexImage", "BsdfTranslucent", "Emission", "MixShader", "ShaderToRGB", "Emission", "OutputMaterial"))
page.image, nt.nodes.active = bpy.data.images["page"], page
thin.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
own.inputs["Color"].default_value, own.inputs["Strength"].default_value = (1, 0, 0, 1), 2
nt.links.new(own.outputs[0], half.inputs[1])
nt.links.new(thin.outputs[0], half.inputs[2])
nt.links.new(half.outputs[0], read.inputs[0])
nt.links.new(read.outputs["Color"], glow.inputs["Color"])
nt.links.new(glow.outputs[0], out.inputs[0])
before, count = shape(), len(nt.nodes)
for turn, want in ((0, 0), (3.14159265, 1)):
    sun.rotation_euler.x = turn
    white = Unlit([paper], 1.0)
    nt.nodes.active = page
    assert light() == want, turn
    white.restore()
seen.pixels[:] = page.image.pixels[:]
lit = Lit([paper], seen, "UVMap")
assert np.allclose(baked(), (1.25, 0.25, 0.25), atol=0.02), baked()
lit.restore()
assert shape() == before and len(nt.nodes) == count

# The sky's light on a white surface: an even sky gives its own colour all round, one lit from above more to what looks up.
import tempfile  # noqa: E402

assert sky_light(sc, tempfile.gettempdir()) is None
sc.world = bpy.data.worlds.new("even")
sc.world.use_nodes = True
wt = sc.world.node_tree
ground = next(n for n in wt.nodes if n.bl_idname == "ShaderNodeBackground")
ground.inputs["Color"].default_value = (0.5, 0.25, 1, 1)
ways = np.array([(0, 0, 1), (0, 0, -1), (1, 0, 0), (0, 1, 0)], dtype=np.float32)
assert np.allclose(sky_light(sc, tempfile.gettempdir())(ways), [(0.5, 0.25, 1)] * 4, atol=0.01)
at, sep = wt.nodes.new("ShaderNodeTexCoord"), wt.nodes.new("ShaderNodeSeparateXYZ")
for axis in "XYZ":  # the sky is 1 + the direction's part along the axis: 1 + 2/3 of the normal's falls on a surface
    wt.links.new(at.outputs["Generated"], sep.inputs[0])
    add = wt.nodes.new("ShaderNodeMath")
    add.inputs[1].default_value = 1.0
    wt.links.new(sep.outputs[axis], add.inputs[0])
    wt.links.new(add.outputs[0], ground.inputs["Color"])
    want = 1 + 2 / 3 * ways["XYZ".index(axis) == np.arange(3)[None].repeat(4, 0)]
    assert np.allclose(sky_light(sc, tempfile.gettempdir())(ways)[:, 0], want, atol=0.02), axis

# A sheet with its outline shell in one mesh: the shell comes off when the sheet looks different on its back.
import bmesh  # noqa: E402

bpy.ops.mesh.primitive_plane_add()
both = bpy.context.object
names = [bpy.data.materials.new(n) for n in ("canvas", "unused", "line")]
for m in names:
    m.use_nodes = True
    both.data.materials.append(m)
shell = bmesh.new()
shell.from_mesh(both.data)
for f in bmesh.ops.duplicate(shell, geom=list(shell.faces))["geom"]:
    if isinstance(f, bmesh.types.BMFace):
        f.material_index = 2
shell.to_mesh(both.data)
assert len(both.data.polygons) == 2 and take_off_shell(both, {"line"}) is None
ct = names[0].node_tree
ct.links.new(ct.nodes.new("ShaderNodeNewGeometry").outputs["Backfacing"],
             next(n for n in ct.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled").inputs["Roughness"])
assert take_off_shell(both, {"other"}) is None
line = take_off_shell(both, {"line"})
assert [[s.material.name for s in o.material_slots] for o in (both, line)] == [["canvas"], ["line"]]
assert [o.data.polygons[0].material_index for o in (both, line)] == [0, 0]
assert [len(o.data.polygons) for o in (both, line)] == [1, 1] and line.users_collection == both.users_collection
print("flat_styles ok")
