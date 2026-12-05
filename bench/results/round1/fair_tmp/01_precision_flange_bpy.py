
import bpy, bmesh, math

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.unit_settings.system = 'METRIC'

def make_pbr(name, color, metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat

mat_floor = make_pbr("checker", (0.78, 0.79, 0.81), 0.0, 0.55)
mat_steel = make_pbr("brushed_steel", (0.64, 0.67, 0.72), 0.94, 0.28)
mat_alum = make_pbr("brushed_aluminum", (0.84, 0.86, 0.89), 0.96, 0.24)
mat_gold = make_pbr("gold", (0.94, 0.74, 0.30), 1.0, 0.16)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, -0.01))
floor = bpy.context.active_object
floor.name = "floor"
floor.scale = (6.0, 6.0, 0.02)
bpy.ops.object.transform_apply(scale=True)
floor.data.materials.append(mat_floor)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.07))
flange = bpy.context.active_object
flange.name = "flange"
flange.scale = (1.2, 0.72, 0.14)
bpy.ops.object.transform_apply(scale=True)
bev = flange.modifiers.new("Bevel", 'BEVEL')
bev.width = 0.025
bev.segments = 2
bpy.ops.object.modifier_apply(modifier=bev.name)

def cut_cyl(target, r, h, loc, segs=32):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=r, depth=h, location=loc)
    cutter = bpy.context.active_object
    mod = target.modifiers.new("Cut", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = cutter
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(cutter, do_unlink=True)

cut_cyl(flange, 0.20, 0.4, (0, 0, 0.07), 32)
for bx, by in [(-0.42,-0.20), (-0.42,0.20), (0.42,-0.20), (0.42,0.20)]:
    cut_cyl(flange, 0.06, 0.4, (bx, by, 0.07), 20)
flange.data.materials.append(mat_steel)

bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.28, depth=0.16, location=(0, 0, 0.22))
collar = bpy.context.active_object
collar.name = "collar"
cut_cyl(collar, 0.20, 0.4, (0, 0, 0.22), 32)
collar.data.materials.append(mat_alum)

bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.055, depth=0.05, location=(-0.42, -0.20, 0.165))
bolt0 = bpy.context.active_object
bolt0.name = "bolt_0"
bolt0.data.materials.append(mat_gold)
for i, (bx, by) in enumerate([(-0.42,0.20), (0.42,-0.20), (0.42,0.20)], 1):
    b = bpy.data.objects.new(f"bolt_{i}", bolt0.data)
    b.location = (bx, by, 0.165)
    scene.collection.objects.link(b)

light_data = bpy.data.lights.new("key", type='AREA')
light_data.energy = 160
light_data.size = 1.8
light_obj = bpy.data.objects.new("key", light_data)
light_obj.location = (2.5, -2.5, 3.5)
scene.collection.objects.link(light_obj)

cam_data = bpy.data.cameras.new("hero")
cam_data.lens = 55
cam_obj = bpy.data.objects.new("hero", cam_data)
cam_obj.location = (1.8, -1.8, 1.4)
scene.collection.objects.link(cam_obj)
scene.camera = cam_obj

bpy.ops.export_scene.gltf(filepath="bench/results/round1/fair_tmp/01_precision_flange_bpy.glb", export_format='GLB')
