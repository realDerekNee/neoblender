import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.05))
plate = bpy.context.active_object
plate.name = "plate"
plate.scale = (1.2, 0.8, 0.1)
bpy.ops.object.transform_apply(scale=True)

def cut(target, radius, x, y, segs):
    bpy.ops.mesh.primitive_cylinder_add(vertices=segs, radius=radius, depth=0.3, location=(x, y, 0.05))
    tool = bpy.context.active_object
    mod = target.modifiers.new("hole", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = tool
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)

cut(plate, 0.2, 0, 0, 48)
for x in (-0.45, 0.45):
    for y in (-0.25, 0.25):
        cut(plate, 0.05, x, y, 32)

mat = bpy.data.materials.new("brushed_steel")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.64, 0.67, 0.72, 1.0)
bsdf.inputs["Metallic"].default_value = 0.95
bsdf.inputs["Roughness"].default_value = 0.3
plate.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
