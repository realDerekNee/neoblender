"""Procedural and Box-projected textures and normal maps keep their place when parts are joined for the bakes, with
Vector plugged in or not:
blender -b --factory-startup --python-exit-code 1 --python interop/web/test_coord_swap.py"""
import ast
import os
import sys
import tempfile

import bpy
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import box_projection  # noqa: E402

tree = ast.parse(open(os.path.join(here, "blend_to_web.py")).read())
names = "CoordSwap", "sphere_map", "part_coords"
exec(compile(ast.Module([n for n in tree.body if getattr(n, "name", "") in names], []), "coords", "exec"))
own_normals = own_tangents = True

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
# Rounded parts, so every side of a Box projection and the blends between them are seen; none has a UV map.
parts, dups, without_uvs = [], [], set()
for x, turn in ((-1.7, (0.4, 0.3, 0.5)), (1.7, (0.6, 1.5, 0.2)), (0, (2.9, -0.7, 1.9))):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=24, radius=1.4, location=(x, 0, 0), rotation=turn,
                                         calc_uvs=False)
    o = bpy.context.object
    bpy.ops.object.shade_smooth()
    o.data.materials.append(mat)
    parts.append(o)
    without_uvs.add(o.data.name)
# Generated has a space of its own: set by hand on one sphere and one flat part, Blender's own on another flat part.
for x in (-1.2, 1.2):
    bpy.ops.mesh.primitive_plane_add(size=1.4, location=(x, 2.3, 0), rotation=(0.2, 0.3, 0.4), calc_uvs=False)
    bpy.context.object.data.materials.append(mat)
    parts.append(bpy.context.object)
    without_uvs.add(bpy.context.object.data.name)
for o in parts[1], parts[3]:
    o.data.use_auto_texspace = False
    o.data.texspace_location, o.data.texspace_size = (0.1, 0.0, 0.2), (1.0, 2.0, 0.5)
bpy.context.view_layer.update()
for o in parts:
    me = o.data.copy()
    part_coords(me, o)  # noqa: F821
    dups.append(bpy.data.objects.new("part", me))
    sc.collection.objects.link(dups[-1])
    dups[-1].matrix_world = o.matrix_world.copy()
for o in parts:
    part_coords(o.data)  # noqa: F821
bpy.ops.object.select_all(action="DESELECT")
for d in dups:
    d.select_set(True)
bpy.context.view_layer.objects.active = dups[0]
bpy.ops.object.join()
proxy = bpy.context.object
bpy.ops.object.transform_apply()
picture = bpy.data.images.new("picture", 64, 64, alpha=True, float_buffer=True)
v, u = np.mgrid[0:64, 0:64] / 64
picture.pixels.foreach_set(np.stack([u, v, (u * 8 % 1 > 0.5) * 1.0, 0.3 + 0.7 * v], -1).astype(np.float32).ravel())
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


def check(what, limit=2e-3, left_alone=True, rows=96):
    """`rows`: how much of the picture counts, from the bottom; the flat parts are at the top."""
    apart, before = shot(False), (len(nt.links), len(nt.nodes))
    swap = CoordSwap([mat])  # noqa: F821
    joined, alone = shot(True), shot(False)
    swap.restore()
    apart, joined, alone = (a[:rows * 96 * 4] for a in (apart, joined, alone))
    # (White Noise is another number wherever its coordinates differ by a rounding error.)
    assert apart.std() > 0.05, what
    assert np.abs(joined - apart).mean() < limit, (what, "joined", np.abs(joined - apart).mean())
    assert not left_alone or np.abs(alone - apart).mean() < limit, (what, "left alone", np.abs(alone - apart).mean())
    assert (len(nt.links), len(nt.nodes)) == before, what


def shader(kind):
    nt.nodes.clear()
    tex, emit, out = (nt.nodes.new("ShaderNode" + k) for k in (kind, "Emission", "OutputMaterial"))
    nt.links.new(next(o for o in tex.outputs if o.enabled), emit.inputs[0])
    nt.links.new(emit.outputs[0], out.inputs[0])
    return tex, emit


for kind in ("Brick", "Checker", "Gabor", "Gradient", "Magic", "Noise", "Voronoi", "Wave", "WhiteNoise"):
    for coord in (None, "Object"):
        tex, _ = shader("Tex" + kind)
        if coord:
            nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs[coord], tex.inputs["Vector"])
        check((kind, coord), 9 if kind == "WhiteNoise" and coord else 5e-3)

for blend in (0.0, 0.2, 1.0):
    for output in ("Color", "Alpha"):
        tex, emit = shader("TexImage")
        tex.image, tex.projection, tex.projection_blend = picture, "BOX", blend
        nt.links.new(nt.nodes.new("ShaderNodeTexCoord").outputs["Object"], tex.inputs["Vector"])
        nt.links.new(tex.outputs[output], emit.inputs[0])
        check(("Box", blend, output), 5e-3)

tex, emit = shader("TexCoord")
nt.links.new(tex.outputs["Normal"], emit.inputs[0])
check("Normal")

tex, emit = shader("NormalMap")
tex.inputs["Color"].default_value = 0.8, 0.35, 0.8, 1
# Only joined parts carry the UVs for it. A flat part without UVs has no tangents in Cycles either (its sphere map is a
# line), so what comes out there means nothing.
check("Normal Map", 3e-3, left_alone=False, rows=70)
print("coord swap ok")
