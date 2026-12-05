import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

def material(name, rgb, rough=0.5):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    return m

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.1))
base = bpy.context.active_object
base.name = "base"
base.scale = (6.0, 4.0, 0.2)
base.data.materials.append(material("concrete", (0.52, 0.53, 0.54), 0.85))

bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.15, depth=2.5, location=(-2.25, -1.5, 0.2 + 1.25))
col0 = bpy.context.active_object
col0.name = "col_0"
col0.data.materials.append(material("white", (0.9, 0.9, 0.88), 0.7))
i = 1
for y in (-1.5, 0.0, 1.5):
    for x in (-2.25, -0.75, 0.75, 2.25):
        if (x, y) == (-2.25, -1.5):
            continue
        c = bpy.data.objects.new(f"col_{i}", col0.data)  # linked duplicate, shared mesh
        c.location = (x, y, 0.2 + 1.25)
        bpy.context.scene.collection.objects.link(c)
        i += 1

bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.2 + 2.5 + 0.1))
roof = bpy.context.active_object
roof.name = "roof"
roof.scale = (6.4, 4.4, 0.2)
roof.data.materials.append(material("walnut", (0.34, 0.21, 0.13), 0.4))

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
