"""Procedural textures keep their place when parts are joined for the bakes, with Vector plugged in or not:
blender -b --factory-startup --python-exit-code 1 --python interop/web/test_coord_swap.py"""
import ast
import os
import tempfile

import bpy
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
tree = ast.parse(open(os.path.join(here, "blend_to_web.py")).read())
exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", "") == "CoordSwap"], []), "CoordSwap", "exec"))

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine, sc.cycles.samples, sc.cycles.use_denoising = "CYCLES", 1, False
sc.cycles.pixel_filter_type, sc.cycles.filter_width = "BOX", 0.01
sc.render.resolution_x = sc.render.resolution_y = 96
sc.view_settings.view_transform, sc.render.image_settings.file_format = "Raw", "OPEN_EXR"
sc.render.filepath = os.path.join(tempfile.mkdtemp(), "shot.exr")
mat = bpy.data.materials.new("m")
mat.use_nodes = True
nt = mat.node_tree
parts = []
for x, size in ((-1.5, 1.0), (0.8, 2.6)):
    bpy.ops.mesh.primitive_cube_add(size=size, location=(x, 0, 0), rotation=(0.4, 0.3, 0.5))
    parts.append(bpy.context.object)
    parts[-1].data.materials.append(mat)
    me = parts[-1].data
    co = np.array([v.co for v in me.vertices], dtype=np.float32)
    for name, v in (("nb_obj", co), ("nb_gen", (co - co.min(0)) / np.ptp(co, axis=0))):
        me.attributes.new(name, "FLOAT_VECTOR", "POINT").data.foreach_set("vector", v.ravel())
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.duplicate()
bpy.context.view_layer.objects.active = bpy.context.selected_objects[0]
bpy.ops.object.join()
proxy = bpy.context.object
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.location, sc.camera = (0, 0, 9), cam
sc.collection.objects.link(cam)


def shot(joined):
    proxy.hide_render = not joined
    for o in parts:
        o.hide_render = joined
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(sc.render.filepath)
    a = np.array(img.pixels[:])
    bpy.data.images.remove(img)
    return a


for kind in ("Brick", "Checker", "Gabor", "Gradient", "Magic", "Noise", "Voronoi", "Wave", "WhiteNoise"):
    for coord in (None, "Object"):
        nt.nodes.clear()
        tex, emit, out = (nt.nodes.new("ShaderNode" + k) for k in ("Tex" + kind, "Emission", "OutputMaterial"))
        nt.links.new(next(o for o in tex.outputs if o.enabled), emit.inputs[0])
        nt.links.new(emit.outputs[0], out.inputs[0])
        if coord:
            nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs[coord], tex.inputs["Vector"])
        apart, before = shot(False), len(nt.links)
        swap = CoordSwap([mat])
        joined = shot(True)
        swap.restore()
        # White Noise is another number wherever its coordinates differ by a rounding error
        if not (kind == "WhiteNoise" and coord):
            assert np.abs(joined - apart).mean() < 2e-3, (kind, coord, np.abs(joined - apart).mean())
        assert len(nt.links) == before and len(nt.nodes) == 3 + bool(coord)
print("coord swap ok")
