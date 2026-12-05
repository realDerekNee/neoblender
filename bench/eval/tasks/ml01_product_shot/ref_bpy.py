import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def material(name, rgb, metallic, rough):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m

def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat('-Z', 'Y').to_euler()

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.5, depth=0.3, location=(0, 0, 0.15))
plinth = bpy.context.active_object
plinth.name = "plinth"
plinth.data.materials.append(material("matte_black", (0.0056, 0.0056, 0.0056), 0.0, 0.7))  # #111111 -> linear

bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.3, location=(0, 0, 0.6))
ball = bpy.context.active_object
ball.name = "ball"
ball.data.materials.append(material("gold", (0.94, 0.74, 0.30), 1.0, 0.15))

target = (0, 0, 0.6)
key_data = bpy.data.lights.new("key", type='AREA')
key_data.energy = 300
key_data.size = 1.5
key = bpy.data.objects.new("key", key_data)
key.location = (2, -2, 3)
scene.collection.objects.link(key)
aim(key, target)

cam_data = bpy.data.cameras.new("hero")
cam_data.lens = 85
cam = bpy.data.objects.new("hero", cam_data)
cam.location = (2.5, -2.5, 1.6)
scene.collection.objects.link(cam)
aim(cam, target)
scene.camera = cam

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
