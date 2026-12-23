"""Isolate the scattering and reflection terms. These crops are not a timing baseline."""

import json, sys, os
from pathlib import Path
import bpy

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

src, dst, w, samples, x, y = sys.argv[sys.argv.index("--") + 1 :]
w, samples, x, y = map(int, (w, samples, x, y))
data = json.loads(Path(src).read_text())
os.environ["NB_VOLUME_CACHE"] = str(Path(dst).resolve() / "vdb")
compile_scene(data)
for lamp in bpy.data.lights:
    if lamp.type == "SPOT":
        lamp.shadow_soft_size = 0
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
devices = [dev.name for dev in prefs.devices if dev.use]
assert devices
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
sc = bpy.context.scene
sc.render.engine = "CYCLES"
c = sc.cycles
c.device = "GPU"
c.use_adaptive_sampling = False
c.use_denoising = False
assert c.volume_bounces == data["environment"].get("volume_bounces", 0)
sc.render.resolution_x = w
sc.render.resolution_y = h = w * 9 // 16
sc.render.resolution_percentage = 100
sc.render.use_persistent_data = False
sc.render.dither_intensity = 0
sc.render.use_border = True
sc.render.use_crop_to_border = True
sc.render.border_min_x = x / 1920
sc.render.border_max_x = (x + 96) / 1920
sc.render.border_min_y = (1080 - y - 96) / 1080
sc.render.border_max_y = (1080 - y) / 1080
fmt = sc.render.image_settings
fmt.media_type = "MULTI_LAYER_IMAGE"
fmt.file_format = "OPEN_EXR_MULTILAYER"
fmt.color_depth = "32"
fmt.exr_codec = "NONE"
c.seed = 117
c.samples = samples
vl = bpy.context.view_layer
for f in [
    "glossy_direct",
    "glossy_indirect",
    "glossy_color",
    "transmission_direct",
    "transmission_indirect",
    "transmission_color",
]:
    setattr(vl, "use_pass_" + f, True)
for f in ["volume_direct", "volume_indirect", "volume_scatter", "volume_transmit", "volume_majorant"]:
    setattr(vl.cycles, "use_pass_" + f, True)
print("def", c.volume_biased, flush=True)


def draw(tag):
    sc.render.filepath = str(Path(dst).resolve() / (tag + ".exr"))
    bpy.ops.render.render(write_still=True)


draw("default")
c.volume_biased = True
draw("march")
c.volume_biased = False
for i in [1, 4, 20, 0]:
    c.sample_clamp_indirect = i
    draw("clamp" + str(i))
c.sample_clamp_indirect = 10
for l in bpy.data.lights:
    if l.name.lower() != "rim":
        l.energy = 0
draw("rim")
c.sample_clamp_indirect = 0
draw("nocap")
