"""flat_styles.py on a small material: blender -b --factory-startup --python-exit-code 1 --python interop/web/test_flat_styles.py"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flat_styles import CULL, Lit, Unlit, explicit_emission, for_eevee, reads_shader  # noqa: E402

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
less = top.inputs[0].links[0].from_node
assert less.operation == "SUBTRACT" and less.inputs[0].links[0].from_socket.name == "Backfacing"
assert less.inputs[1].links[0].from_socket.name == "Is Shadow Ray"
print("flat_styles ok")
