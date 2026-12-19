"""Create linked, transformed placements of one surface in the fixture camera."""

import sys
from pathlib import Path

import bpy

s = bpy.context.scene
s.view_layers["Ground"].use = False
s.render.use_compositing = False
s.compositing_node_group = None
b = s.view_layers["Hero"]
b.use_pass_ambient_occlusion = True
b.use_pass_vector = False
b.layer_collection.children["Subjects"].exclude = True
b.layer_collection.children["Backdrop"].indirect_only = False
a = bpy.data.collections.new("Instanced clay")
obj = bpy.data.objects["Clay"].copy()
obj.name = "Placed sphere"
obj.animation_data_clear()
obj.location = (0, 0, 0)
a.objects.link(obj)
for j in range(4):
    empty = bpy.data.objects.new("Duplicate", None)
    empty.instance_type = "COLLECTION"
    empty.instance_collection = a
    empty.location = ((j - 1.5) * 1.55, 0, 0.8)
    empty.scale = (0.72 + 0.09 * j, 0.95, 1.1 - 0.13 * j)
    empty.rotation_euler.y = 0.33 * j
    s.collection.objects.link(empty)
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
