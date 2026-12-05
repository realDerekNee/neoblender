import bpy, math

bpy.ops.wm.read_factory_settings(use_empty=True)

sections = [(0.0, 1.0, 0.0), (1.0, 0.7, 30.0), (2.0, 0.4, 60.0)]  # (z, side, rotation deg)
verts = []
for z, side, rot in sections:
    h = side / 2
    a = math.radians(rot)
    c, s = math.cos(a), math.sin(a)
    for x, y in [(-h, -h), (h, -h), (h, h), (-h, h)]:
        verts.append((x * c - y * s, x * s + y * c, z))

faces = [(3, 2, 1, 0)]  # bottom cap
for k in range(len(sections) - 1):
    b0, b1 = 4 * k, 4 * (k + 1)
    for j in range(4):
        jn = (j + 1) % 4
        faces.append((b0 + j, b0 + jn, b1 + jn, b1 + j))
faces.append((8, 9, 10, 11))  # top cap

me = bpy.data.meshes.new("tower")
me.from_pydata(verts, [], faces)
me.update()
tower = bpy.data.objects.new("tower", me)
bpy.context.scene.collection.objects.link(tower)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
