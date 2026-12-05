import bpy

bpy.ops.wm.read_factory_settings(use_empty=True)

path = [(0, 0, 0.06), (1.0, 0, 0.06), (1.0, 0.8, 0.06), (1.0, 0.8, 0.8)]
cu = bpy.data.curves.new("pipe", 'CURVE')
cu.dimensions = '3D'
cu.bevel_depth = 0.06
cu.bevel_resolution = 4
cu.use_fill_caps = True
sp = cu.splines.new('POLY')
sp.points.add(len(path) - 1)
for p, (x, y, z) in zip(sp.points, path):
    p.co = (x, y, z, 1.0)
pipe = bpy.data.objects.new("pipe", cu)
bpy.context.scene.collection.objects.link(pipe)
bpy.context.view_layer.objects.active = pipe
pipe.select_set(True)
bpy.ops.object.convert(target='MESH')

mat = bpy.data.materials.new("copper")
bsdf = mat.node_tree.nodes["Principled BSDF"]
bsdf.inputs["Base Color"].default_value = (0.95, 0.64, 0.54, 1.0)
bsdf.inputs["Metallic"].default_value = 1.0
bsdf.inputs["Roughness"].default_value = 0.25
pipe.data.materials.append(mat)

bpy.ops.export_scene.gltf(filepath="output.glb", export_format='GLB')
