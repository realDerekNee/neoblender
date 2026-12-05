import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.4, depth=0.8, location=(0, 0, 0.4))
cup = bpy.context.active_object
cup.name = "cup"

# Hollow it out: subtract an inner cylinder that starts 0.03 m above the ground and pokes through the top.
bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.37, depth=0.8, location=(0, 0, 0.03 + 0.4))
inner = bpy.context.active_object
mod = cup.modifiers.new("hollow", 'BOOLEAN')
mod.operation = 'DIFFERENCE'
mod.object = inner
bpy.context.view_layer.objects.active = cup
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(inner, do_unlink=True)

mat = bpy.data.materials.new("ceramic")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.92, 0.92, 0.9, 1.0)
bsdf.inputs["Roughness"].default_value = 0.1
cup.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
