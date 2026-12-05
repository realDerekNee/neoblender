import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
target = Vector((0, 0, 1.4))

bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.12, depth=1.2, location=(0, 0, 0.6))
bpy.context.active_object.name = "pedestal"
bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.25, location=(0, 0, 1.45))
bpy.context.active_object.name = "head"

for name, pos, watts in [("key", (2, -2, 2.5), 400), ("fill", (-2.5, -1.5, 1.8), 150), ("rim", (0, 2.5, 2.8), 250)]:
    ld = bpy.data.lights.new(name, type='AREA')
    ld.energy = watts
    ld.size = 1.0
    lo = bpy.data.objects.new(name, ld)
    lo.location = pos
    lo.rotation_euler = (target - Vector(pos)).to_track_quat('-Z', 'Y').to_euler()
    scene.collection.objects.link(lo)

cd = bpy.data.cameras.new("hero")
cd.lens = 50
cam = bpy.data.objects.new("hero", cd)
cam.location = (0, -4, 1.5)
cam.rotation_euler = (target - cam.location).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(cam)
scene.camera = cam

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
