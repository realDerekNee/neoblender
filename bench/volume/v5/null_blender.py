"""Two 50% mirrors and an area source seen after exactly two bounces.
Change only the placement of zero-surface, near-vacuum volume boundaries.
Measure the complete Cycles path, including its unmodified path flags.
"""

from pathlib import Path
from math import pi
import sys, time, json
import numpy as np
import bpy

folder = Path(sys.argv[-2]).resolve()
group = sys.argv[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
assert any(dev.use for dev in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
scene = bpy.context.scene
scene.world = bpy.data.worlds.new("Black")
scene.world.color = (0.0, 0.0, 0.0)
scene.world.use_nodes = True
for node in scene.world.node_tree.nodes:
    if node.type == "BACKGROUND":
        node.inputs["Strength"].default_value = 0
scene.render.engine = "CYCLES"
c = scene.cycles
c.device = "GPU"
c.use_adaptive_sampling = False
c.use_denoising = False
c.samples = 128
c.volume_bounces = 0
c.blur_glossy = 0
c.sample_clamp_indirect = 10.0
c.seed = 1061
scene.render.resolution_x = scene.render.resolution_y = 48
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
im = scene.render.image_settings
im.file_format = "OPEN_EXR"
im.color_depth = "32"
im.color_mode = "RGB"
p = folder / (group + ".exr")
scene.render.filepath = str(p)
bpy.ops.object.camera_add(location=(0, 0, 4))
camera = bpy.context.object
scene.camera = camera
camera.data.type = "ORTHO"
camera.data.ortho_scale = 0.08


def material(name, kind, port):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    nodes.clear()
    out = nodes.new("ShaderNodeOutputMaterial")
    m = nodes.new(kind)
    mat.node_tree.links.new(m.outputs[0], out.inputs[port])
    return mat, m


mirror, bsdf = material("Half", "ShaderNodeBsdfAnisotropic", "Surface")
bsdf.inputs["Color"].default_value = (0.5, 0.5, 0.5, 1)
bsdf.inputs["Roughness"].default_value = 0
for i, x in enumerate((0, 3)):
    bpy.ops.mesh.primitive_plane_add(size=1.3, location=(x, 0, 0), rotation=(0, (1 - 2 * i) * pi / 4, 0))
    bpy.context.object.data.materials.append(mirror)
bpy.ops.object.light_add(type="AREA", location=(3, 0, 2.25))
light = bpy.context.object.data
light.shape = "SQUARE"
light.size = 1.5
fog, node = material("Almost vacuum", "ShaderNodeVolumeScatter", "Volume")
node.inputs["Color"].default_value = (1, 1, 1, 1)
node.inputs["Density"].default_value = 0.0001


def box(name, x, z, width, height):
    bpy.ops.mesh.primitive_cube_add(size=1, location=(x, 0, z))
    item = bpy.context.object
    item.name = name
    item.scale = (width, 4, height)
    item.data.materials.append(fog)
    return item


objects = {
    "all": box("eye in fog", 1.5, 2, 8, 8),
    "all_but_eye": box("eye outside", 1.5, 0, 8, 6),
    "origin": box("start inside", 0, 1.5, 2, 7),
    "first": box("on earlier segments", 0, 0, 2, 5),
    "last": box("last mirror in fog", 3, 0, 1.5, 6),
    "lamp": box("enter", 3, 2, 1.5, 2),
    "sheet": box("enter then leave", 3, 0.52, 1.5, 0.5),
}
routes = {
    "vacuum": [],
    "inside": ["all"],
    "whole": ["all_but_eye"],
    "last": ["last"],
    "enter": ["lamp"],
    "cross": ["sheet"],
    "previous_enter": ["first", "lamp"],
    "origin_enter": ["origin", "lamp"],
    "reenter": ["sheet", "lamp"],
    "previous_reenter": ["first", "sheet", "lamp"],
}
rows = []
start = time.perf_counter()
light.energy = {"low": 2, "high": 2000, "dark": 0}[group]
for route, active in routes.items():
    for name, obj in objects.items():
        obj.hide_render = name not in active
    for policy in ("default", "no_rr"):
        c.min_light_bounces = 0 if policy == "default" else 32
        c.min_transparent_bounces = 0 if policy == "default" else 32
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(p), check_existing=False)
        buf = np.array(image.pixels[:], float).reshape(-1, 4)[:, :3]
        bpy.data.images.remove(image)
        assert np.isfinite(buf).all() and (buf.mean() > 0 if group != "dark" else buf.max() < 1.0e-8)
        rows.append(
            dict(
                route=route,
                policy=policy,
                group=group,
                energy=light.energy,
                mean=buf.mean(),
                sd_pixel=buf.std(),
            )
        )
        print("NULL", rows[-1], flush=True)
p.unlink()
(folder / (group + ".json")).write_text(json.dumps(rows, indent=2) + "\n")
print("V2JSON " + json.dumps(dict(seconds=time.perf_counter() - start)))
