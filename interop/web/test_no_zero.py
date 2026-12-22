"""blender -b --factory-startup --python-exit-code 1 --python interop/web/test_no_zero.py"""
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from no_zero import NoZero, raised  # noqa: E402

assert raised((1, 0.5, 0, 1)) == [1, 0.5, 0.01, 1]
assert raised((0.8, 0.8, 0.8, 1)) is None and raised((0, 0, 0, 1)) is None
m = bpy.data.materials.new("heart")
m.use_nodes = True
nt = m.node_tree
d = nt.nodes.new("ShaderNodeBsdfDiffuse")
d.inputs["Color"].default_value = (1, 0.5, 0, 1)
r = nt.nodes.new("ShaderNodeValToRGB")
r.color_ramp.elements[1].color = (0, 0.4, 0, 1)
z = NoZero([m, None])
assert abs(d.inputs["Color"].default_value[2] - 0.01) < 1e-6
assert abs(r.color_ramp.elements[1].color[0] - 0.01) < 1e-6 and max(r.color_ramp.elements[0].color[:3]) == 0
z.restore()
assert d.inputs["Color"].default_value[2] == 0 and r.color_ramp.elements[1].color[0] == 0
print("no_zero ok")
