"""blender -b --factory-startup --python-exit-code 1 --python interop/web/test_clip_wall.py"""
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clip_wall import turn_away  # noqa: E402

# A box one metre from the camera (at the origin, looking along -Z): its near and far side are the wall.
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
me = bpy.context.object.data
mat = bpy.data.materials.new("plaster")
me.materials.append(mat)
area = sum(f.area for f in me.polygons)
m = np.eye(4)
m[2, 3] = -1.5
wall = [f.index for f in me.polygons if abs(f.normal.z) > 0.9]
assert len(wall) == 2
turn_away(me, wall, m)
one = [f for f in me.polygons if me.materials[f.material_index].name == "plaster one-sided"]
assert len(me.polygons) == 6 and len(one) == 2 and abs(sum(f.area for f in me.polygons) - area) < 1e-5
assert all(f.normal.z < -0.9 for f in one), "both look away from the camera"
assert me.materials[one[0].material_index].use_backface_culling and not mat.use_backface_culling
assert me.materials[one[0].material_index]["nb_wall"] == 1
rest = [f for f in me.polygons if f not in one]
assert all(f.normal.dot(f.center) > 0 for f in rest), "the others are as they were"
print("clip wall ok")
