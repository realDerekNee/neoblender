"""rays.py, baked: blender -b --factory-startup --python-exit-code 1 --python interop/web/test_rays.py"""
import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rays import Unseen, unseen  # noqa: E402

sc = bpy.context.scene
for o in list(sc.objects):
    bpy.data.objects.remove(o)
sc.render.engine, sc.cycles.device, sc.cycles.samples = "CYCLES", "CPU", 4
sc.world = None
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = math.pi
sc.collection.objects.link(sun)

# A floor and a sheet over it in one mesh, as the proxy joins them; the sheet's part casts no shadow.
me = bpy.data.meshes.new("both")
me.from_pydata([(x, y, z) for z in (0, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], [],
               [(0, 1, 2, 3), (4, 5, 6, 7)])
uv = me.uv_layers.new(name="uv").uv
for i, l in enumerate(((0, 0), (1, 0), (1, 1), (0, 1)) + ((0, 2), (1, 2), (1, 3), (0, 3))):
    uv[i].vector = l
o = bpy.data.objects.new("both", me)
sc.collection.objects.link(o)
mat = bpy.data.materials.new("m")
mat.use_nodes = True
me.materials.append(mat)
o.visible_shadow = False
assert unseen(o) == (1.0, 0.0, 0.0)
o.visible_shadow = True
assert unseen(o) == (0.0, 0.0, 0.0)
a = me.attributes.new("off", "FLOAT_VECTOR", "POINT")
a.data.foreach_set("vector", np.repeat([(0.0, 0, 0), (1.0, 0, 0)], 4, axis=0).astype(np.float32).ravel())
nt = mat.node_tree
img = bpy.data.images.new("light", 8, 8, float_buffer=True)
tex = nt.nodes.new("ShaderNodeTexImage")
tex.image = img
nt.nodes.active = tex
o.select_set(True)
bpy.context.view_layer.objects.active = o


def floor():
    bpy.ops.object.bake(type="DIFFUSE", pass_filter={"DIRECT"}, margin=0)
    px = np.empty(8 * 8 * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    return float(px.reshape(8, 8, 4)[2:6, 2:6, 0].mean())


assert floor() < 0.01
count = len(nt.nodes)
through = Unseen([mat], "off")
assert abs(floor() - 1) < 0.02
through.restore()
assert len(nt.nodes) == count and floor() < 0.01
print("rays ok")
