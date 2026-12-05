import bpy, bmesh, math

bpy.ops.wm.read_factory_settings(use_empty=True)

profile = [(0, 0), (0.30, 0), (0.36, 0.25), (0.28, 0.60), (0.16, 0.85), (0.20, 1.00), (0, 1.00)]

bm = bmesh.new()
verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=64, use_merge=True)
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

me = bpy.data.meshes.new("vase")
bm.to_mesh(me)
bm.free()
vase = bpy.data.objects.new("vase", me)
bpy.context.scene.collection.objects.link(vase)

mat = bpy.data.materials.new("ceramic")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.92, 0.92, 0.9, 1.0)
bsdf.inputs["Roughness"].default_value = 0.1
vase.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
