"""A two-second dolly and focus pull between two ceramic spheres."""
import math

import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end = 1, 49
scene.render.fps = 24
scene.render.engine = "CYCLES"

bpy.ops.mesh.primitive_plane_add(size=8)
for name, x, y, color in [
    ("Coral", -0.14, 0, (0.85, 0.12, 0.04, 1)),
    ("Jade", 0.20, 0.90, (0.04, 0.55, 0.38, 1)),
]:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(x, y, 0.14))
    bpy.ops.object.shade_smooth()
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = color
    bpy.context.object.data.materials.append(material)

bpy.ops.object.light_add(type="AREA", location=(-0.4, -0.3, 1.6))
light = bpy.context.object.data
light.energy, light.size = 55, 1.2

bpy.ops.object.camera_add(rotation=(math.pi / 2, 0, 0))
camera = scene.camera = bpy.context.object
camera.name = "Dolly"
data = camera.data
data.dof.use_dof = True
for frame, y, lens, focus, aperture in [
    (1, -1.5, 42, 1.5, 1.4),
    (49, -1.0, 58, 1.9, 3.2),
]:
    camera.location = (0, y, 0.16)
    camera.keyframe_insert(data_path="location", frame=frame)
    data.lens = lens
    data.dof.focus_distance = focus
    data.dof.aperture_fstop = aperture
    for path in ("lens", "dof.focus_distance", "dof.aperture_fstop"):
        data.keyframe_insert(data_path=path, frame=frame)
scene.frame_set(1)
