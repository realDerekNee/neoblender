# R16 native bpy fixture: Blender 5.3 behaviours that the native adapter models.
# Compare with real Blender:  neoblender bpy <this> --blender-only  vs  --native-only.
import bpy

# No factory reset: Blender's startup Cube (material "Material"), Camera and Light
# stay in the default "Collection" and are exported/rendered.
bpy.ops.mesh.primitive_cube_add(size=1.0, location=(3.0, 0.0, 0.5))
plate = bpy.context.active_object
plate.name = "Plate"
plate.scale = (1.2, 0.8, 0.1)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)

# An EXACT Boolean apply leaves the slotless plate one empty material slot.
bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.2, depth=1.0, location=(3.0, 0.0, 0.5))
cutter = bpy.context.active_object
mod = plate.modifiers.new("Hole", 'BOOLEAN')
mod.object = cutter
mod.solver = 'EXACT'
bpy.context.view_layer.objects.active = plate
bpy.ops.object.modifier_apply(modifier=mod.name)
bpy.data.objects.remove(cutter, do_unlink=True)

# A noise-driven roughness graph in slot 1: no face uses it, so Blender neither
# renders nor exports it (the plate keeps the default surface).
steel = bpy.data.materials.new("BrushedSteel")
nt = steel.node_tree
bsdf = nt.nodes["Principled BSDF"]
bsdf.inputs["Metallic"].default_value = 1.0
noise = nt.nodes.new("ShaderNodeTexNoise")
remap = nt.nodes.new("ShaderNodeMapRange")
remap.inputs["To Min"].default_value = 0.25
remap.inputs["To Max"].default_value = 0.5
nt.links.new(noise.outputs["Fac"], remap.inputs["Value"])
nt.links.new(remap.outputs["Result"], bsdf.inputs["Roughness"])
plate.data.materials.append(steel)

# use_nodes is a no-op in 5.x: the node colour is what renders and exports.
clay = bpy.data.materials.new("Clay")
clay.use_nodes = False
clay.diffuse_color = (1.0, 0.0, 0.0, 1.0)
clay.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.4, 0.8, 1.0)

# Shade Auto Smooth adds a "Smooth by Angle" modifier the default glTF export skips.
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.4, depth=1.0, location=(-3.0, 0.0, 0.5))
post = bpy.context.active_object
post.name = "Post"
post.data.materials.append(clay)
bpy.ops.object.shade_auto_smooth(angle=0.6)

# Move the post from the default collection to the scene collection.
bpy.context.scene.collection.objects.link(post)
bpy.context.collection.objects.unlink(post)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
