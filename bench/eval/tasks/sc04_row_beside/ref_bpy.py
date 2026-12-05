import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

x = 0.0
for i, s in enumerate([0.2, 0.3, 0.4, 0.5]):
    bpy.ops.mesh.primitive_cube_add(size=s, location=(x + s / 2, 0, s / 2))
    bpy.context.active_object.name = f"cube_{i + 1}"
    x += s + 0.1

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
