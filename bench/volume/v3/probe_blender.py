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
im = sc.render.image_settings
im.file_format = "PNG"
im.color_depth = "8"
im.color_mode = "RGB"
c.seed = 117
c.samples = samples
print(
    "PRESET",
    c.volume_bounces,
    c.sample_clamp_indirect,
    c.blur_glossy,
    c.volume_step_rate,
    c.min_light_bounces,
    c.min_transparent_bounces,
    flush=True,
)


def draw(name):
    sc.render.filepath = str(Path(dst).resolve() / (name + ".png"))
    bpy.ops.render.render(write_still=True)


draw("base")
for key, val in [
    ("sample_clamp_indirect", 0),
    ("blur_glossy", 0),
    ("min_light_bounces", 12),
    ("min_transparent_bounces", 12),
    ("volume_step_rate", 0.25),
    ("use_light_tree", False),
]:
    old = getattr(c, key)
    setattr(c, key, val)
    draw(key)
    setattr(c, key, old)
