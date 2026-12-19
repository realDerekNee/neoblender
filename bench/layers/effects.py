"""Make a second fixture from the first to exercise holdout, linking and catcher."""

import sys
from pathlib import Path

import bpy

s = bpy.context.scene
subjects = s.view_layers["Hero"]
s.view_layers["Ground"].use = False
floor = bpy.data.objects["Floor"]
subjects.layer_collection.children["Backdrop"].indirect_only = False
floor.is_shadow_catcher = True
subjects.cycles.use_pass_shadow_catcher = True
occluders = bpy.data.collections.new("Matte")
s.collection.children.link(occluders)
bpy.ops.mesh.primitive_cube_add(size=1, location=(-0.65, -1.2, 0.62), scale=(0.45, 0.25, 1.5))
cut = bpy.context.object
for c in list(cut.users_collection):
    c.objects.unlink(cut)
occluders.objects.link(cut)
cut.name = "Cut"
subjects.layer_collection.children[occluders.name].holdout = True
receivers = bpy.data.collections.new("Receivers")
for name in ("Floor", "Chrome", "Glass", "Lantern"):
    receivers.objects.link(bpy.data.objects[name])
lamp = next(o for o in s.objects if o.type == "LIGHT")
lamp.light_linking.receiver_collection = receivers
s.render.use_compositing = False
s.compositing_node_group = None
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
