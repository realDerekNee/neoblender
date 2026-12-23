"""node_groups.py on a small group: blender -b --factory-startup --python-exit-code 1 --python interop/web/test_node_groups.py"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from node_groups import open_groups  # noqa: E402

g = bpy.data.node_groups.new("paper", "ShaderNodeTree")
for name, kind in (("Tint", "NodeSocketColor"), ("Rough", "NodeSocketFloat"), ("Grain", "NodeSocketColor"),
                   ("Bend", "NodeSocketVector")):
    g.interface.new_socket(name=name, in_out="INPUT", socket_type=kind)
g.interface.new_socket(name="BSDF", in_out="OUTPUT", socket_type="NodeSocketShader")
new = g.nodes.new
gi, go, bsdf, ramp, way = (new(k) for k in ("NodeGroupInput", "NodeGroupOutput", "ShaderNodeBsdfPrincipled",
                                            "ShaderNodeValToRGB", "NodeReroute"))
ramp.color_ramp.elements.new(0.25).color = (1, 0, 0, 1)
ramp.color_ramp.interpolation = "CONSTANT"
g.links.new(gi.outputs["Tint"], bsdf.inputs["Base Color"])
g.links.new(gi.outputs["Rough"], bsdf.inputs["Roughness"])
g.links.new(gi.outputs["Grain"], way.inputs[0])
g.links.new(way.outputs[0], ramp.inputs[0])
g.links.new(ramp.outputs["Color"], bsdf.inputs["Emission Color"])
g.links.new(gi.outputs["Bend"], bsdf.inputs["Normal"])
g.links.new(bsdf.outputs[0], go.inputs[0])

mat = bpy.data.materials.new("m")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
out, use, tex = (nt.nodes.new("ShaderNode" + k) for k in ("OutputMaterial", "Group", "TexImage"))
use.node_tree = g
use.inputs["Rough"].default_value = 0.25
use.inputs["Grain"].default_value = (0.5, 0.25, 1, 1)
nt.links.new(tex.outputs["Color"], use.inputs["Tint"])
nt.links.new(use.outputs[0], out.inputs["Surface"])

assert open_groups(mat) == 1 and open_groups(mat) == 0
p = out.inputs["Surface"].links[0].from_node
assert p.bl_idname == "ShaderNodeBsdfPrincipled"
assert p.inputs["Base Color"].links[0].from_node == tex  # what fed the group
assert p.inputs["Roughness"].default_value == 0.25  # the group's own value, not the shader's default
assert not p.inputs["Normal"].links  # an unset normal stays the surface's
r = p.inputs["Emission Color"].links[0].from_node
assert [round(e.position, 2) for e in r.color_ramp.elements] == [0, 0.25, 1] and r.color_ramp.interpolation == "CONSTANT"
through = r.inputs[0].links[0].from_node
assert through.bl_idname == "NodeReroute"  # its own value isn't read, so the group's arrives by a link
assert [round(v, 2) for v in through.inputs[0].links[0].from_node.outputs[0].default_value] == [0.5, 0.25, 1, 1]
assert not any(n.bl_idname == "ShaderNodeGroup" for n in nt.nodes)
print("node_groups ok")
