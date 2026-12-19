"""Independent Blender baseline, original unmodified shaders, geometry and camera."""

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import job, out, r, sc

r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
devices = [d.name for d in prefs.devices if d.use]
assert devices
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
c = sc.cycles
c.device = "GPU"
r.use_persistent_data = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
c.samples = job["spp"]
# Classroom's SceneAction keys cycles.seed to 1 at frame 1. Keep geometry
# animation intact, but do not let the evaluated graph overwrite our seed.
if sc.animation_data and sc.animation_data.action:
    for layer in sc.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    if curve.data_path == "cycles.seed":
                        curve.mute = True
c.seed = job["seed"]
c.use_animated_seed = False
c.time_limit = 0
c.use_adaptive_sampling = False
c.use_denoising = not job["ref"]
c.denoiser = "OPENIMAGEDENOISE"
c.denoising_use_gpu = True
for layer in sc.view_layers:
    layer.samples = 0

total = np.zeros((r.resolution_y, r.resolution_x, 4), np.float64)
times = []
seen = set()
seeds = []
chunks = job.get("chunks", 1)
for i in range(job["runs"] * chunks):
    c.seed = job["seed"] + i if job["ref"] else job["seed"]
    seeds.append(c.seed)
    start = time.perf_counter()
    if bpy.ops.render.render() != {"FINISHED"}:
        raise RuntimeError("Cycles did not finish")
    times.append((time.perf_counter() - start) * 1000)
    if c.seed != seeds[-1] or c.samples != job["spp"] or c.use_denoising == job["ref"]:
        raise RuntimeError("scene overrode benchmark settings")
    if chunks > 1:
        # Render Result has no accessible pixels in background Blender. Read its
        # unclipped scene-linear float EXR, not a display-transformed PNG.
        tmp = out / "chunk.exr"
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        bpy.data.images["Render Result"].save_render(str(tmp), scene=sc)
        im = bpy.data.images.load(str(tmp), check_existing=False)
        values = np.empty(total.size, np.float32)
        im.pixels.foreach_get(values)
        pixels = values.tobytes()
        if pixels in seen or not np.all(np.isfinite(values)):
            raise RuntimeError("duplicate or invalid reference chunk")
        seen.add(pixels)
        total += values.reshape(total.shape)
        bpy.data.images.remove(im)
        tmp.unlink()
        time.sleep(max(0.4, min(times[-1] / 1000, 2.0)))
if chunks > 1:
    im = bpy.data.images.new("mean", width=r.resolution_x, height=r.resolution_y, float_buffer=True)
    im.pixels.foreach_set((total / chunks).astype(np.float32).ravel())
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
else:
    im = bpy.data.images["Render Result"]
im.save_render(str(out / (job["tag"] + ".png")), scene=sc)
print(
    "RESULT "
    + json.dumps(
        dict(
            device=devices,
            seeds=seeds,
            ms=times,
            blender=bpy.app.version_string,
            frame=sc.frame_current,
            exposure=sc.view_settings.exposure,
            width=r.resolution_x,
            denoise=c.use_denoising,
        )
    )
)
