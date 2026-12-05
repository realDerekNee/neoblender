import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

def material(name, rgb, rough=0.5):
    m = bpy.data.materials.new(name)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    return m

def box(name, size, center, mat):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=center)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = size
    ob.data.materials.append(mat)
    return ob

top = 1.0 + 0.04  # board top surface
box("board", (1.2, 0.3, 0.04), (0, 0, 1.02), material("walnut", (0.34, 0.21, 0.13)))
box("red_cube", (0.2, 0.2, 0.2), (-0.6 + 0.1, -0.15 + 0.1, top + 0.1), material("red", (0.672, 0.019, 0.019)))
bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.08, depth=0.25, location=(0, 0, top + 0.125))
jar = bpy.context.active_object
jar.name = "jar"
jar.data.materials.append(material("ceramic", (0.9, 0.9, 0.88), 0.1))
box("tall_box", (0.15, 0.15, 0.3), (0.6 - 0.075, 0.15 - 0.075, top + 0.15), material("blue", (0.012, 0.036, 0.1)))

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
