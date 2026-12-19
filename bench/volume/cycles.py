"""Inside Blender. Share geometry, materials, lighting and projection with gpu_bench."""

import json
from pathlib import Path
import statistics
import sys
import time

import bpy

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

src, dst, w, h, counts, runs, denoise, bounces = sys.argv[sys.argv.index("--") + 1 :]
data = json.loads(Path(src).read_text())
compile_scene(data)
scene = bpy.context.scene
# The NB IR defines a delta spot. Blender defaults to a finite emitter.
for light in bpy.data.lights:
    if light.type == "SPOT":
        light.shadow_soft_size = 0
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
assert any(d.use for d in prefs.devices)
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
scene.render.engine = "CYCLES"
c = scene.cycles
c.device = "GPU"
c.volume_bounces = int(bounces)
c.use_adaptive_sampling = False
c.use_denoising = bool(int(denoise))
c.denoiser = "OPENIMAGEDENOISE"
if hasattr(c, "denoising_use_gpu"):
    c.denoising_use_gpu = True
c.seed = 117 if int(runs) == 1 else 42
scene.render.resolution_x, scene.render.resolution_y = int(w), int(h)
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.render.dither_intensity = 0
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
scene.render.image_settings.color_depth = "8"
scene.render.image_settings.compression = 0
for spp in map(int, counts.split(",")):
    c.samples = spp
    times = []
    name = Path(src).stem
    png = str(Path(dst).resolve() / f"{name}_{spp}spp.png")
    scene.render.filepath = png
    for _ in range(int(runs)):
        start = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        end = time.perf_counter()
        bpy.data.images["Render Result"].save_render(png + ".w.png")
        times.append(((end - start) - (time.perf_counter() - end)) * 1000)
        Path(png + ".w.png").unlink()
    print(
        "CYCLESJSON",
        json.dumps(
            dict(
                scene=name,
                spp=spp,
                device=[d.name for d in prefs.devices if d.use],
                denoise=c.use_denoising,
                bounces=c.volume_bounces,
                view=scene.view_settings.view_transform,
                version=bpy.app.version_string,
                first_ms=times[0],
                ms=times,
                warm_ms=statistics.median(times[1:]) if len(times) > 1 else None,
                png=png,
            )
        ),
        flush=True,
    )
