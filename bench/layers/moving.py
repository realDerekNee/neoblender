"""Add independent shadow linking and a moving, deforming object to effects.blend."""
import sys
from pathlib import Path

import bpy

scene = bpy.context.scene
lamp = next(o for o in scene.objects if o.type == "LIGHT")
blockers = bpy.data.collections.new("Casters")
# Receiver set in effects.py includes Chrome and excludes Clay. Shadow
# linking below does the opposite, detecting a swapped light-link mask.
for name in ("Floor", "Clay", "Glass", "Lantern", "Cut"):
    blockers.objects.link(bpy.data.objects[name])
lamp.light_linking.blocker_collection = blockers
o = bpy.data.objects["Chrome"]
o.shape_key_add(name="Basis")
key = o.shape_key_add(name="Bend")
for v in key.data:
    v.co.x += 0.8 * max(v.co.z + .4, 0.0)
    v.co.z += .15 * v.co.y
for frame, factor in ((0, 0.), (1, .25), (2, .7)):
    key.value = factor
    key.keyframe_insert(data_path="value", frame=frame)
scene.frame_set(1)
scene.render.use_motion_blur = False
scene.view_layers["Hero"].use_pass_vector = True
bpy.ops.wm.save_as_mainfile(filepath=str(Path(sys.argv[sys.argv.index("--") + 1]).resolve()))
