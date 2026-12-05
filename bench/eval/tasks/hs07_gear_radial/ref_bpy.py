import bpy, math

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.5, depth=0.12, location=(0, 0, 0.06))
gear = bpy.context.active_object
gear.name = "gear"

def boolean(target, tool, op):
    mod = target.modifiers.new(op.lower(), 'BOOLEAN')
    mod.operation = op
    mod.object = tool
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)

for k in range(12):
    a = math.radians(30 * k)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.54 * math.cos(a), 0.54 * math.sin(a), 0.06), rotation=(0, 0, a))
    tooth = bpy.context.active_object
    tooth.scale = (0.14, 0.10, 0.12)
    boolean(gear, tooth, 'UNION')

bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.12, depth=0.4, location=(0, 0, 0.06))
boolean(gear, bpy.context.active_object, 'DIFFERENCE')

mat = bpy.data.materials.new("steel")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.64, 0.67, 0.72, 1.0)
bsdf.inputs["Metallic"].default_value = 0.95
bsdf.inputs["Roughness"].default_value = 0.3
gear.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
