import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

oak = bpy.data.materials.new("oak")
oak.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.64, 0.44, 0.25, 1.0)

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.75 - 0.025))
top = bpy.context.active_object
top.name = "tabletop"
top.scale = (1.2, 0.8, 0.05)
top.data.materials.append(oak)

leg_h = 0.75 - 0.05
for sx in (-1, 1):
    for sy in (-1, 1):
        x = sx * (0.6 - 0.05 - 0.03)
        y = sy * (0.4 - 0.05 - 0.03)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, leg_h / 2))
        leg = bpy.context.active_object
        leg.scale = (0.06, 0.06, leg_h)
        leg.data.materials.append(oak)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
