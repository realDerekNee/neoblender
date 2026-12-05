import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.2))
block = bpy.context.active_object
block.name = "block"
block.scale = (1.0, 0.6, 0.4)
bpy.ops.object.transform_apply(scale=True)

bev = block.modifiers.new("fillet", 'BEVEL')
bev.width = 0.08
bev.segments = 4
bev.limit_method = 'NONE'
bpy.ops.object.modifier_apply(modifier=bev.name)

mat = bpy.data.materials.new("matte_white")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.9, 0.9, 0.88, 1.0)
bsdf.inputs["Metallic"].default_value = 0.0
bsdf.inputs["Roughness"].default_value = 0.7
block.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
