import bpy, math

bpy.ops.wm.read_factory_settings(use_empty=True)

snow = bpy.data.materials.new("snow")
snow.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.95, 0.95, 0.95, 1.0)
snow.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.8
carrot = bpy.data.materials.new("carrot")
carrot.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (1.0, 0.195, 0.0, 1.0)  # #FF7A00 linear

z = 0.0
for name, r in [("base", 0.5), ("middle", 0.35), ("head", 0.22)]:
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=r, location=(0, 0, z + r))
    ob = bpy.context.active_object
    ob.name = name
    ob.data.materials.append(snow)
    head_center = z + r
    z += 2 * r

# Cone: depth along local Z, apex at +Z. Rotate +90 deg about X so the apex points to -Y.
bpy.ops.mesh.primitive_cone_add(vertices=24, radius1=0.05, radius2=0.0, depth=0.25,
                                location=(0, -0.22 - 0.125, head_center), rotation=(math.radians(90), 0, 0))
nose = bpy.context.active_object
nose.name = "nose"
nose.data.materials.append(carrot)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
