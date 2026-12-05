
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return m

m_conc = make_mat("concrete", (0.52, 0.53, 0.54), 0.0, 0.85)
m_marb = make_mat("marble", (0.92, 0.91, 0.89), 0.0, 0.15)
m_wht = make_mat("matte_white", (0.91, 0.90, 0.88), 0.0, 0.68)
m_wal = make_mat("walnut", (0.34, 0.21, 0.13), 0.0, 0.40)
m_gold = make_mat("gold", (0.94, 0.74, 0.30), 1.0, 0.14)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
g = bpy.context.active_object; g.scale = (16, 16, 0.02); g.data.materials.append(m_conc)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.12))
plaza = bpy.context.active_object; plaza.scale = (6.0, 4.4, 0.24); plaza.data.materials.append(m_marb)
bpy.ops.object.transform_apply(scale=True)
bev = plaza.modifiers.new("Bevel", 'BEVEL'); bev.width = 0.03; bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.18, depth=2.6, location=(-2.4, -1.6, 1.54))
col0 = bpy.context.active_object; col0.data.materials.append(m_wht)
coords = [(-0.8,-1.6),(0.8,-1.6),(2.4,-1.6),(-2.4,1.6),(-0.8,1.6),(0.8,1.6),(2.4,1.6)]
for i, (cx, cy) in enumerate(coords, 1):
    c = bpy.data.objects.new(f"col_{i}", col0.data)
    c.location = (cx, cy, 1.54)
    scene.collection.objects.link(c)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 2.97))
roof = bpy.context.active_object; roof.scale = (6.6, 5.0, 0.26); roof.data.materials.append(m_wal)
bpy.ops.object.transform_apply(scale=True)
bev2 = roof.modifiers.new("Bevel", 'BEVEL'); bev2.width = 0.04; bev2.segments = 2
bpy.ops.object.modifier_apply(modifier=bev2.name)

bpy.ops.mesh.primitive_torus_add(major_radius=0.65, minor_radius=0.16, major_segments=36, minor_segments=18, location=(0, 0, 1.25))
sc = bpy.context.active_object; sc.data.materials.append(m_gold)
sc.rotation_euler = (math.radians(65), 0, math.radians(25))
sc.keyframe_insert("rotation_euler", frame=0)
sc.rotation_euler = (math.radians(65), 0, math.radians(205))
sc.keyframe_insert("rotation_euler", frame=60)

sun_d = bpy.data.lights.new("sun", type='SUN'); sun_d.energy = 4.2; sun_d.color = (1.0, 0.85, 0.66)
sun_o = bpy.data.objects.new("sun", sun_d); scene.collection.objects.link(sun_o)
sun_o.rotation_euler = Vector((-0.7, -0.5, -0.45)).to_track_quat('-Z', 'Y').to_euler()

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 35
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
target = Vector((0, 0, 1.3))
for f, pos in [(0, Vector((6.8, -6.2, 2.6))), (60, Vector((4.2, -4.4, 1.7)))]:
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat('-Z', 'Y').to_euler()
    cam.keyframe_insert("location", frame=f)
    cam.keyframe_insert("rotation_euler", frame=f)

bpy.ops.export_scene.gltf(filepath="bench/results/round1/fair_tmp/04_architectural_pavilion_bpy.glb", export_format='GLB')
