
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4, transmission=0.0, ior=1.45, emission=None, em_str=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    bsdf.inputs["Transmission Weight"].default_value = transmission
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return m

m_floor = make_mat("marble", (0.92, 0.91, 0.89), 0.0, 0.15)
m_walnut = make_mat("walnut", (0.34, 0.21, 0.13), 0.0, 0.40)
m_neon = make_mat("neon", (0.15, 0.92, 1.0), 0.0, 0.2, emission=(0.15, 0.92, 1.0), em_str=8.0)
m_glass = make_mat("glass", (0.91, 0.96, 1.0), 0.0, 0.04, transmission=0.94, ior=1.52)
m_gold = make_mat("gold", (0.94, 0.74, 0.30), 1.0, 0.12)
m_car = make_mat("car_paint", (0.85, 0.11, 0.16), 0.35, 0.20)
m_chrome = make_mat("chrome", (0.95, 0.96, 0.98), 1.0, 0.04)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
fl = bpy.context.active_object; fl.scale = (10, 10, 0.02); fl.data.materials.append(m_floor)

bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.95, depth=0.22, location=(0, 0, 0.11))
plinth = bpy.context.active_object; plinth.data.materials.append(m_walnut)

bpy.ops.mesh.primitive_torus_add(major_radius=0.86, minor_radius=0.018, major_segments=48, minor_segments=14, location=(0, 0, 0.238))
ring = bpy.context.active_object; ring.data.materials.append(m_neon)

bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=0.18, location=(0, 0, 0.62))
orb = bpy.context.active_object; orb.data.materials.append(m_gold)
for f in range(0, 61, 4):
    orb.location = (0, 0, 0.62 + 0.08 * math.sin(2 * math.pi * f / 60.0))
    orb.keyframe_insert(data_path="location", frame=f)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(-0.62, 0.15, 0.40))
acc_b = bpy.context.active_object; acc_b.scale = (0.24, 0.24, 0.36); acc_b.data.materials.append(m_chrome)
acc_b.rotation_euler = (0, 0, 0); acc_b.keyframe_insert(data_path="rotation_euler", frame=0)
acc_b.rotation_euler = (0, 0, math.pi); acc_b.keyframe_insert(data_path="rotation_euler", frame=60)

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 50
cam_d.dof.use_dof = True; cam_d.dof.aperture_fstop = 2.8; cam_d.dof.focus_distance = 3.6
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
target = Vector((0, 0, 0.58))
for f in range(0, 61, 3):
    u = f / 60.0
    az = math.radians(-50 + 120 * u)
    el = math.radians(22)
    pos = target + Vector((3.4 * math.cos(el) * math.cos(az), 3.4 * math.cos(el) * math.sin(az), 3.4 * math.sin(el)))
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat('-Z', 'Y').to_euler()
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_euler", frame=f)

bpy.ops.export_scene.gltf(filepath="bench/results/round1/fair_tmp/02_studio_product_turntable_bpy.glb", export_format='GLB')
