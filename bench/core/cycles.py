"""Blender-side independent reference and warm timing. Requires a Metal GPU."""

import json
import sys
import time
from pathlib import Path

import bpy

args = json.loads(sys.argv[sys.argv.index("--") + 1])
out = Path(args["out"])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
devices = [d.name for d in prefs.devices if d.use]
assert devices
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU"
scene.render.resolution_x, scene.render.resolution_y = 640, 360
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.render.dither_intensity = 0
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.compression = 0
scene.cycles.use_adaptive_sampling = False
scene.cycles.seed = 117 if args["reference"] else 42
scene.cycles.use_denoising = not args["reference"]
if scene.cycles.use_denoising:
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
for spp in args["spp"]:
    scene.cycles.samples = spp
    times = []
    path = out / f"cycles_{spp}.png"
    scene.render.filepath = str(path)
    for i in range(1 if args["reference"] else 4):
        t = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        total = time.perf_counter() - t
        t = time.perf_counter()
        bpy.data.images["Render Result"].save_render(str(out / "write.png"))
        write = time.perf_counter() - t
        (out / "write.png").unlink()
        times.append((total - write) * 1000)
    rec = {
        "device": "METAL",
        "gpu": devices,
        "blender": bpy.app.version_string,
        "spp": spp,
        "denoise": scene.cycles.use_denoising,
        "view": scene.view_settings.view_transform,
        "ms": times,
        "warm_ms": sorted(times[1:])[1] if len(times) > 1 else None,
        "png": str(path),
    }
    print("CYCLESJSON", json.dumps(rec), flush=True)
