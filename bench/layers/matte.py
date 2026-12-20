"""Small controlled holdout scene for the thin-matte and Z passes."""

import sys
from pathlib import Path

import bpy

root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
root.mkdir(exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.render.resolution_x = 96
scene.render.resolution_y = 24
scene.render.resolution_percentage = 100
scene.render.film_transparent = True
scene.render.use_compositing = False
scene.cycles.max_bounces = 2
scene.cycles.transparent_max_bounces = 128
scene.cycles.use_adaptive_sampling = scene.cycles.use_denoising = False
scene.view_layers[0].use_pass_z = True
bpy.ops.object.camera_add(location=(0, 0, 8))
scene.camera = bpy.context.object
scene.camera.data.lens = 27
scene.camera.data.sensor_width = 36


def card(x, z, size, alpha):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(x, 0, z))
    ob = bpy.context.object
    ob.is_holdout = True
    material = bpy.data.materials.new(f"Matte {alpha}")
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Alpha"].default_value = alpha
    ob.data.materials.append(material)


for i, a in enumerate((0., .125, .25, .49, .51, .75, .99, 1.)):
    card(i-3.5, 2, 1., a)
card(0, -2, 20., 1.)
card(0, 4, 20., 0.)
for minimum in (0, 1):
    scene.cycles.min_transparent_bounces = minimum
    bpy.ops.wm.save_as_mainfile(filepath=str(root/f"matte-{minimum}.blend"), copy=True)
