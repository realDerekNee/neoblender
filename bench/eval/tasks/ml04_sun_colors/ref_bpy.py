import bpy
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def srgb_to_linear(hexstr):
    out = []
    for i in (0, 2, 4):
        c = int(hexstr[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return out

for x, hexcol, metallic, rough in [(-1, "D62828", 0.0, 0.5), (0, "2A9D8F", 0.0, 0.3), (1, "1D3557", 0.8, 0.25)]:
    bpy.ops.mesh.primitive_cube_add(size=0.5, location=(x, 0, 0.25))
    ob = bpy.context.active_object
    m = bpy.data.materials.new(hexcol)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*srgb_to_linear(hexcol), 1.0)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    ob.data.materials.append(m)

sun_data = bpy.data.lights.new("sun", type='SUN')
sun_data.energy = 3.0
sun = bpy.data.objects.new("sun", sun_data)
sun.rotation_euler = Vector((-0.5, -0.3, -0.8)).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(sun)

cd = bpy.data.cameras.new("hero")
cd.lens = 50
cam = bpy.data.objects.new("hero", cd)
cam.location = (0, -5, 2)
cam.rotation_euler = (Vector((0, 0, 0.25)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
scene.collection.objects.link(cam)
scene.camera = cam

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
