"""Measure the Blender render operator and its own Cycles/OIDN output in short calls."""

import os, sys, json, time, shutil
from pathlib import Path
import bpy

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene


def render(row):
    name, i, cap, threshold, source, destination = row
    d = Path(destination)
    src = Path(source)
    data = json.loads(src.read_text())
    os.environ["NB_VOLUME_CACHE"] = str((src.parent / "vdb").resolve())
    start = time.perf_counter()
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
    r6 = os.getenv("NB_VOLUME_PROFILE") == "r6"
    assert r6 == (d.parent == Path("target/vol7/port6/ladder"))
    if r6:
        c.sample_clamp_indirect = 0
        c.blur_glossy = 0
        c.glossy_bounces = 8
    transport = (c.sample_clamp_indirect, c.blur_glossy, c.glossy_bounces)
    assert transport == ((0, 0, 8) if r6 else (10, 1, 4))
    c.seed = 4727
    c.use_adaptive_sampling = True
    c.adaptive_threshold = threshold
    c.adaptive_min_samples = 8
    c.samples = cap
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_quality = "HIGH"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_use_gpu = True
    sc.view_layers[0].cycles.use_denoising = True
    assert c.volume_bounces == data["environment"].get("volume_bounces", 0)
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    sc.render.resolution_percentage = 100
    sc.render.use_persistent_data = True
    sc.render.dither_intensity = 0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    sc.render.image_settings.compression = 5
    assert sc.view_settings.view_transform == "AgX" and c.use_adaptive_sampling and c.use_denoising
    d.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    result = bpy.ops.render.render(write_still=False)
    t1 = time.perf_counter()
    assert "FINISHED" in result
    bpy.data.images["Render Result"].save_render(str(d.resolve()), scene=sc)
    t2 = time.perf_counter()
    assert d.is_file() and d.stat().st_size > 4000
    rec = dict(
        scene=name,
        frame=i,
        indirect=transport[0],
        blur=transport[1],
        glossy=transport[2],
        max_spp=c.samples,
        threshold=c.adaptive_threshold,
        minimum=c.adaptive_min_samples,
        device=devices[0],
        seed=c.seed,
        adaptive=c.use_adaptive_sampling,
        denoiser=c.denoiser,
        quality=c.denoising_quality,
        prefilter=c.denoising_prefilter,
        passes=c.denoising_input_passes,
        allow_gpu=c.denoising_use_gpu,
        view=sc.view_settings.view_transform,
        setup_s=t0 - start,
        render_s=t1 - t0,
        write_s=t2 - t1,
        png_s=t2 - t0,
        path=str(d),
    )
    print("R7CY " + json.dumps(rec), flush=True)
    return t2 - start


jobs = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
started = time.monotonic()
peaks = {}
for j, row in enumerate(jobs):
    n, i, cap, threshold, *_ = row
    # Admission only, never a substitute for measured render time.
    rate = 0.076
    if n == "phone":
        rate = 0.005 if threshold >= 0.01 else 0.009 if threshold >= 0.005 else 0.015
    k = n, cap, threshold
    cost = peaks.get(k, rate * cap + 2.4)
    if j and time.monotonic() - started + 1.12 * cost > 39:
        break
    if j and shutil.disk_usage(".").free < 8.25 * 2**30:
        break
    span = render(row)
    peaks[k] = max(span, peaks.get(k, 0))
