import bpy, math

bpy.ops.wm.read_factory_settings(use_empty=True)

mat = bpy.data.materials.new("oak")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.64, 0.44, 0.25, 1.0)
bsdf.inputs["Roughness"].default_value = 0.5

for x in (-0.3, 0.3):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, 0, 1.0))
    rail = bpy.context.active_object
    rail.scale = (0.08, 0.08, 2.0)
    rail.data.materials.append(mat)

for i in range(7):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.03, depth=0.6, location=(0, 0, 0.25 * (i + 1)),
                                        rotation=(0, math.radians(90), 0))
    bpy.context.active_object.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
