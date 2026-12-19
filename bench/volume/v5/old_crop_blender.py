"""Isolate the scattering and reflection terms. These crops are not a timing baseline."""

import json, sys, os
from pathlib import Path
import bpy

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

src = Path(sys.argv[-1])
dst = src.parent
w, samples, x, y = 1920, 1024, 912, 480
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
sc.render.border_max_x = (x + 384) / 1920
sc.render.border_min_y = (1080 - y - 256) / 1080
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


draw(src.stem)
