"""blender -b --factory-startup --python-exit-code 1 --python interop/web/test_bump_loss.py"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bump_loss import Unbumped, bumpy, losses  # noqa: E402

ids = np.zeros((30, 30), int)
ids[:10], ids[10:20], ids[20:, :3] = 1, 2, 3
plain = np.full((30, 30, 3), 0.5)
bumped = plain.copy()
bumped[:10] *= 0.3
bumped[10:20] *= 0.95
bumped[20:] *= 0.1
lost = losses(bumped, plain, ids)
assert list(lost) == [1] and abs(lost[1] - 0.3) < 1e-6, "2 loses next to nothing, 3 is too small to tell"
assert losses(bumped * 0, plain, ids)[1] == 0.15

g = bpy.data.node_groups.new("weave", "ShaderNodeTree")
b, d = g.nodes.new("ShaderNodeBump"), g.nodes.new("ShaderNodeBsdfDiffuse")
g.links.new(b.outputs[0], d.inputs["Normal"])
cloth, plain_mat = bpy.data.materials.new("cloth"), bpy.data.materials.new("plain")
cloth.use_nodes = plain_mat.use_nodes = True
cloth.node_tree.nodes.new("ShaderNodeGroup").node_tree = g
assert bumpy(cloth) and not bumpy(plain_mat)
u = Unbumped([cloth, plain_mat, cloth])
assert not d.inputs["Normal"].links and not bumpy(cloth)
u.restore()
assert d.inputs["Normal"].links[0].from_node == b
print("bump loss ok")
