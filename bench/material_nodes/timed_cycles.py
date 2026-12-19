"""Run inside a locked Blender process. Time Metal without denoising or adaptivity."""

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

folder, spp, count, *height = sys.argv[sys.argv.index("--") + 1 :]
out = Path(folder).resolve()
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for device in prefs.devices:
    device.use = device.type == "METAL"
devices = [d.name for d in prefs.devices if d.use]
assert devices, "Cycles Metal unavailable"
sc = bpy.context.scene
sc.frame_set(1)
r = sc.render
r.engine = "CYCLES"
r.use_persistent_data = True
if height:
    r.resolution_x = round(int(height[0]) * r.resolution_x / r.resolution_y)
    r.resolution_y = int(height[0])
r.resolution_percentage = 100
r.use_compositing = r.use_sequencer = r.use_border = r.film_transparent = False
c = sc.cycles
c.device = "GPU"
c.samples = int(spp)
c.time_limit = 0
c.use_adaptive_sampling = c.use_denoising = c.use_animated_seed = False
c.seed = 117
for layer in sc.view_layers:
    layer.samples = 0
view_layer = next(layer.name for layer in sc.view_layers if layer.use)
for layer in sc.view_layers:
    layer.use = layer.name == view_layer
times = []
for _ in range(int(count)):
    start = time.perf_counter()
    bpy.ops.render.render(layer=view_layer)
    times.append(1000 * (time.perf_counter() - start))
assert c.samples == int(spp) and c.seed == 117
r.image_settings.file_format = "OPEN_EXR"
r.image_settings.color_depth = "32"
r.image_settings.color_mode = "RGBA"
path = out / "timed.exr"
bpy.data.images["Render Result"].save_render(str(path), scene=sc)
image = bpy.data.images.load(str(path), check_existing=False)
data = np.empty(image.size[0] * image.size[1] * 4, np.float32)
image.pixels.foreach_get(data)
rgb = data.reshape(image.size[1], image.size[0], 4)[::-1, :, :3]
assert np.isfinite(rgb).all() and np.max(rgb) > 0
np.save(out / f"cycles-metal-{spp}.npy", rgb)
path.unlink()
(out / f"cycles-metal-{spp}.json").write_text(
    json.dumps(dict(devices=devices, samples=int(spp), seed=c.seed, ms=times))
)
