import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=0.3, location=(0, 0, 0.3))
orb = bpy.context.active_object
orb.name = "orb"
glass = bpy.data.materials.new("clear_glass")
b = glass.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
b.inputs["Transmission Weight"].default_value = 1.0
b.inputs["IOR"].default_value = 1.45
b.inputs["Roughness"].default_value = 0.02
orb.data.materials.append(glass)

bpy.ops.mesh.primitive_torus_add(major_radius=0.6, minor_radius=0.03, major_segments=64, minor_segments=16,
                                 location=(0, 0, 0.03))
ring = bpy.context.active_object
ring.name = "neon_ring"
neon = bpy.data.materials.new("neon")
b = neon.node_tree.nodes["Principled BSDF"]
cyan = (0.0, 0.784, 1.0, 1.0)  # #00E5FF in linear
b.inputs["Base Color"].default_value = cyan
b.inputs["Emission Color"].default_value = cyan
b.inputs["Emission Strength"].default_value = 10.0
ring.data.materials.append(neon)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
