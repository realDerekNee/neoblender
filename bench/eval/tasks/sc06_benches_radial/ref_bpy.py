import bpy, math

bpy.ops.wm.read_factory_settings(use_empty=True)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.6, depth=0.04, location=(0, 0, 0.73))
bpy.context.active_object.name = "tabletop"
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.06, depth=0.71, location=(0, 0, 0.355))
bpy.context.active_object.name = "pedestal"

for k in range(6):
    a = math.radians(60 * k)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.1 * math.cos(a), 1.1 * math.sin(a), 0.225),
                                    rotation=(0, 0, a))
    bench = bpy.context.active_object
    bench.name = f"bench_{k}"
    bench.scale = (0.3, 0.6, 0.45)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
