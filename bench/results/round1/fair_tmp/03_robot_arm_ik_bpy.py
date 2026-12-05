
import bpy, math
from mathutils import Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = 30
scene.frame_start = 0
scene.frame_end = 60

def make_mat(name, color, metallic=0.0, roughness=0.4, clearcoat=0.0, emission=None, em_str=0.0):
    m = bpy.data.materials.new(name)
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = clearcoat
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str
    return m

m_conc = make_mat("concrete", (0.52, 0.53, 0.54), 0.0, 0.85)
m_blk = make_mat("matte_black", (0.07, 0.075, 0.085), 0.75, 0.38)
m_ti = make_mat("titanium", (0.54, 0.52, 0.50), 0.92, 0.30)
m_car = make_mat("car_paint", (0.91, 0.35, 0.11), 0.35, 0.20, clearcoat=1.0)
m_chr = make_mat("chrome", (0.95, 0.96, 0.98), 1.0, 0.04)
m_alu = make_mat("brushed_aluminum", (0.84, 0.86, 0.89), 0.96, 0.24)
m_neon = make_mat("emissive_cyan", (0.15, 0.92, 1.0), 0.0, 0.2, emission=(0.15, 0.92, 1.0), em_str=4.5)
m_oak = make_mat("oak_wood", (0.64, 0.44, 0.25), 0.0, 0.48)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
fl = bpy.context.active_object; fl.name = "floor"; fl.scale = (8, 8, 0.02); fl.data.materials.append(m_conc)

bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.42, depth=0.18, location=(0, 0, 0.09))
ped = bpy.context.active_object; ped.name = "pedestal"; ped.data.materials.append(m_blk)
bev = ped.modifiers.new("Bevel", 'BEVEL'); bev.width = 0.02; bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

arm_data = bpy.data.armatures.new("robot_arm")
arm_obj = bpy.data.objects.new("robot_arm", arm_data)
scene.collection.objects.link(arm_obj)
bpy.context.view_layer.objects.active = arm_obj
bpy.ops.object.mode_set(mode='EDIT')

b_base = arm_data.edit_bones.new("base")
b_base.head = (0, 0, 0.18); b_base.tail = (0, 0, 0.55)
b_upper = arm_data.edit_bones.new("upper")
b_upper.head = (0, 0, 0.55); b_upper.tail = (0, 0, 1.25); b_upper.parent = b_base
b_fore = arm_data.edit_bones.new("forearm")
b_fore.head = (0, 0, 1.25); b_fore.tail = (0, 0.65, 1.25); b_fore.parent = b_upper
bpy.ops.object.mode_set(mode='OBJECT')

ik_target = bpy.data.objects.new("ik_target", None)
scene.collection.objects.link(ik_target)
ik_target.location = (0.0, 0.65, 1.25); ik_target.keyframe_insert("location", frame=0)
ik_target.location = (0.55, 0.65, 0.42); ik_target.keyframe_insert("location", frame=30)
ik_target.location = (-0.50, 0.70, 1.05); ik_target.keyframe_insert("location", frame=60)

pbone = arm_obj.pose.bones["forearm"]
con = pbone.constraints.new('IK')
con.target = ik_target
con.chain_count = 3

bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.20, depth=0.37, location=(0, 0, 0.365))
turret = bpy.context.active_object; turret.name = "turret"; turret.data.materials.append(m_ti)
turret.parent = arm_obj; turret.parent_type = 'BONE'; turret.parent_bone = "base"

bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.095, depth=0.78, location=(0, 0, 0.90))
upper = bpy.context.active_object; upper.name = "upper_arm"; upper.data.materials.append(m_car)
upper.parent = arm_obj; upper.parent_type = 'BONE'; upper.parent_bone = "upper"

bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.115, location=(0, 0, 1.25))
elbow = bpy.context.active_object; elbow.name = "joint_elbow"; elbow.data.materials.append(m_chr)
elbow.parent = arm_obj; elbow.parent_type = 'BONE'; elbow.parent_bone = "upper"

bpy.ops.mesh.primitive_cylinder_add(vertices=20, radius=0.075, depth=0.70, location=(0, 0.325, 1.25), rotation=(math.pi/2, 0, 0))
fore = bpy.context.active_object; fore.name = "forearm_link"; fore.data.materials.append(m_alu)
fore.parent = arm_obj; fore.parent_type = 'BONE'; fore.parent_bone = "forearm"

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0.68, 1.25))
grip = bpy.context.active_object; grip.name = "gripper"; grip.scale = (0.14, 0.18, 0.10); grip.data.materials.append(m_neon)
grip.parent = arm_obj; grip.parent_type = 'BONE'; grip.parent_bone = "forearm"

bpy.ops.mesh.primitive_cube_add(size=0.28, location=(0.55, 0.65, 0.14))
crate = bpy.context.active_object; crate.name = "target_crate"; crate.data.materials.append(m_oak)
bev2 = crate.modifiers.new("Bevel", 'BEVEL'); bev2.width = 0.02; bev2.segments = 2
bpy.ops.object.modifier_apply(modifier=bev2.name)

for lname, loc, energy, col in [("key", (3.0,-3.2,4.2), 200, (1.0,0.97,0.94)), ("rim", (-2.8,3.0,3.0), 120, (0.74,0.85,1.0))]:
    ld = bpy.data.lights.new(lname, type='AREA'); ld.energy = energy; ld.color = col; ld.size = 2.0
    lo = bpy.data.objects.new(lname, ld); lo.location = loc; scene.collection.objects.link(lo)
    lo.rotation_euler = (Vector((0, 0.2, 0.8)) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()

cam_d = bpy.data.cameras.new("hero"); cam_d.lens = 45
cam = bpy.data.objects.new("hero", cam_d); scene.collection.objects.link(cam); scene.camera = cam
cam.location = (2.5, -2.2, 1.75)
cam.rotation_euler = (Vector((0.15, 0.25, 0.78)) - Vector((2.5, -2.2, 1.75))).to_track_quat('-Z', 'Y').to_euler()

bpy.ops.export_scene.gltf(filepath="bench/results/round1/fair_tmp/03_robot_arm_ik_bpy.glb", export_format='GLB')
