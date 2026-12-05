import bpy, bmesh

bpy.ops.wm.read_factory_settings(use_empty=True)

outline = [(0, 0), (0.6, 0), (0.6, 0.1), (0.1, 0.1), (0.1, 0.5), (0, 0.5)]
bm = bmesh.new()
base = bm.faces.new([bm.verts.new((x, y, 0.0)) for x, y in outline])
ext = bmesh.ops.extrude_face_region(bm, geom=[base])
top_verts = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
bmesh.ops.translate(bm, verts=top_verts, vec=(0, 0, 0.05))
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
me = bpy.data.meshes.new("bracket")
bm.to_mesh(me)
bm.free()
bracket = bpy.data.objects.new("bracket", me)
bpy.context.scene.collection.objects.link(bracket)

for x, y in [(0.35, 0.05), (0.05, 0.3)]:
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.025, depth=0.2, location=(x, y, 0.025))
    tool = bpy.context.active_object
    mod = bracket.modifiers.new("hole", 'BOOLEAN')
    mod.operation = 'DIFFERENCE'
    mod.object = tool
    bpy.context.view_layer.objects.active = bracket
    bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.data.objects.remove(tool, do_unlink=True)

mat = bpy.data.materials.new("brushed_aluminum")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.84, 0.86, 0.89, 1.0)
bsdf.inputs["Metallic"].default_value = 0.95
bsdf.inputs["Roughness"].default_value = 0.25
bracket.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
