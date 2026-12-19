"""Repeat a Cycles border at the registered beam tip. No denoising or adaptive sampling."""

import sys, json, os
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

src, dst, first = sys.argv[sys.argv.index("--") + 1 :]
d = Path(dst).resolve()
os.environ["NB_VOLUME_CACHE"] = str(d / "vdb")
data = json.loads(Path(src).read_text())
compile_scene(data)
for lamp in bpy.data.lights:
    if lamp.type == "SPOT":
        lamp.shadow_soft_size = 0
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for dev in prefs.devices:
    dev.use = dev.type == "METAL"
assert any(dev.use for dev in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
sc = bpy.context.scene
sc.render.engine = "CYCLES"
c = sc.cycles
c.device = "GPU"
c.use_adaptive_sampling = c.use_denoising = False
assert c.volume_bounces == data["environment"].get("volume_bounces", 0)
r = sc.render
r.resolution_x = 1920
r.resolution_y = 1080
r.resolution_percentage = 100
r.dither_intensity = 0
r.use_persistent_data = False
r.use_border = r.use_crop_to_border = True
x, y = 198, 90
r.border_min_x = x / 1920
r.border_max_x = (x + 96) / 1920
r.border_min_y = (1080 - y - 96) / 1080
r.border_max_y = (1080 - y) / 1080
fmt = r.image_settings
fmt.file_format = "OPEN_EXR"
fmt.color_depth = "32"
fmt.color_mode = "RGB"
fmt.exr_codec = "NONE"
c.samples = 2048
for index in range(int(first), int(first) + 4):
    c.seed = 80131 + index * 7919
    p = d / f"border{index}.exr"
    r.filepath = str(p)
    bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(str(p), check_existing=False)
    assert tuple(im.size) == (96, 96)
    buf = np.empty((96, 96, 4), np.float32)
    im.pixels.foreach_get(buf.ravel())
    assert np.isfinite(buf).all() and buf[:, :, :3].max() > 0
    np.save(d / f"border{index}.npy", buf[::-1, :, :3])
