"""object_random.py against the numbers Cycles renders:
blender -b --factory-startup --python-exit-code 1 --python interop/web/test_object_random.py"""
import os
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import object_random  # noqa: E402

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
mat = bpy.data.materials.new("random")
mat.use_nodes = True
nt = mat.node_tree
nt.nodes.clear()
info, emit, out = (nt.nodes.new("ShaderNode" + k) for k in ("ObjectInfo", "Emission", "OutputMaterial"))
nt.links.new(info.outputs["Random"], emit.inputs["Color"])
nt.links.new(emit.outputs[0], out.inputs[0])


def tile(name, x, y, coll, up=0):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(-.5, up - .5, 0), (.5, up - .5, 0), (.5, up + .5, 0), (-.5, up + .5, 0)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    o.location, o["up"] = (x, y, 0), up
    coll.objects.link(o)
    return o


# Four plain objects; four copies of a desk of three parts with one origin, two of them told apart by number only.
plain = [tile(n, x, 0, sc.collection) for x, n in enumerate(("chair", "chair.001", "Cube", "桌子"))]
desk = bpy.data.collections.new("desk")
for up, name in enumerate(("seat.004", "seat.007", "top")):
    tile(name, 0, 0, desk, up)
for x in range(4):
    e = bpy.data.objects.new(f"desk {x}", None)
    e.instance_type, e.instance_collection, e.location = "COLLECTION", desk, (x, 1, 0)
    sc.collection.objects.link(e)

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.type, cam.data.ortho_scale, cam.location = "ORTHO", 4, (1.5, 1.5, 5)
sc.collection.objects.link(cam)
sc.camera = cam
sc.render.engine, sc.cycles.samples, sc.cycles.use_denoising = "CYCLES", 1, False
sc.render.resolution_x, sc.render.resolution_y = 40, 40
sc.view_settings.view_transform = "Raw"
sc.render.image_settings.file_format = "OPEN_EXR"
sc.render.filepath = os.path.join(tempfile.mkdtemp(), "random.exr")
bpy.ops.render.render(write_still=True)
px = np.array(bpy.data.images.load(sc.render.filepath).pixels[:]).reshape(40, 40, 4)[..., 0]


def seen(o):
    p = o.matrix_world.translation
    return px[int((p.y + o["up"]) * 10 + 5), int(p.x * 10 + 5)]


bpy.context.view_layer.update()
for o in plain:
    assert abs(object_random.by_name(o.name) - seen(o)) < 1e-3, o.name
found = object_random.of_instances(bpy.context.evaluated_depsgraph_get())
before = set(sc.objects)
bpy.ops.object.select_all(action="DESELECT")
for o in before:
    o.select_set(o.type == "EMPTY")
bpy.ops.object.duplicates_make_real(use_base_parent=True, use_hierarchy=True)
bpy.context.view_layer.update()
real = [o for o in set(sc.objects) - before if o.type == "MESH"]
given = object_random.made_real(real, found)
assert len(real) == 12 and set(given) == {o.session_uid for o in real}
for o in real:
    assert abs(given[o.session_uid] - seen(o)) < 1e-3, (o.name, given[o.session_uid], seen(o))
assert len({round(v, 4) for v in given.values()}) == 12
print("object_random ok")
