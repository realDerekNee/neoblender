"""Cycles GPU timing for bench/nvidia_vs_cycles.py. Runs inside Blender on a NeoBlender-exported .blend:

  blender -b scene.blend --python bench/cycles_gpu_bench.py -- <json args>

json args: {"out": dir, "stem": name, "w": W, "h": H, "device": "OPTIX", "denoiser": "OPTIX"|"OPENIMAGEDENOISE"|"NONE",
            "adaptive": true, "threshold": 0.01 (optional), "mode": "still"|"anim", "spp": [..] (still) or N (anim),
            "runs": R, "every": K}

Cycles runs in one persistent process with persistent data on (BVH and kernels kept between renders), so the warm
numbers are Cycles' best case for repeated renders. Audited stills with direct_wall=true time one complete
render call, verify Blender started and finished that draw, then save the timed result outside the clock.
Legacy measurements time
bpy.ops.render.render(write_still=True) (scene sync, BVH, path tracing, denoising, view transform, file write) minus
the time of writing the same uncompressed PNG again. Prints one JSON line per result.
"""

import os

import json
import sys
import time

import bpy

args = json.loads(sys.argv[sys.argv.index("--") + 1])
scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = args.get("device", "OPTIX")
prefs.get_devices()
gpus = [d for d in prefs.devices if d.type == prefs.compute_device_type]
for d in prefs.devices:
    d.use = d.type == prefs.compute_device_type
scene.render.engine = "CYCLES"
scene.cycles.device = "GPU" if gpus else "CPU"
scene.render.resolution_x = args["w"]
scene.render.resolution_y = args["h"]
scene.render.resolution_percentage = 100
scene.render.use_persistent_data = True
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.compression = 0
if "dither" in args:
    # Blender dithers 8-bit output by default (intensity 1). References built from float buffers are undithered,
    # which puts a ~53.6 dB floor under every comparison; pass "dither": 0 to compare like with like.
    scene.render.dither_intensity = float(args["dither"])
den = args.get("denoiser", "OPTIX")
scene.cycles.use_denoising = den != "NONE"
if den != "NONE":
    scene.cycles.denoiser = den
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
scene.cycles.use_adaptive_sampling = bool(args.get("adaptive", True))
if "threshold" in args:
    # Noise threshold (Blender default 0.01) with the automatic minimum sample count.
    scene.cycles.adaptive_threshold = float(args["threshold"])
    scene.cycles.adaptive_min_samples = 0
info = {"device": prefs.compute_device_type, "gpus": [d.name for d in gpus], "blender": bpy.app.version_string}



audit = args.get("integration_audit", False)
if audit:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "integrated"))
    from product_controls import configure, receipt
    transport = configure(scene, prefs)

direct_wall = args.get("direct_wall", False)
if direct_wall:
    if not (audit and args["mode"] == "still" and args.get("capture_linear")):
        raise ValueError("direct_wall requires an audited still with linear capture")
    from direct_wall import timed_still
    info["timer"] = "render_call"


def render(path=None):
    if direct_wall:
        return timed_still(bpy, scene, path)
    path = path or os.path.join(args["out"], "_cycles_bench_discard.png")
    scene.render.filepath = path
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    bpy.data.images["Render Result"].save_render(path + ".w.png")
    write_ms = (time.perf_counter() - t) * 1e3
    os.remove(path + ".w.png")
    return max(ms - write_ms, 0.0)


out = args["out"]
stem = args["stem"]
if args["mode"] == "still":
    scene.frame_set(scene.frame_start)
    for spp in args["spp"]:
        scene.cycles.samples = spp
        times = []
        first = None
        for i in range(max(1, args.get("runs", 3))):
            last = i == max(1, args.get("runs", 3)) - 1
            ms = render(f"{out}/{stem}_cycles_{spp}spp.png" if last else None)
            if i == 0:
                first = ms
            else:
                times.append(ms)
        if audit and args.get("capture_linear"):
            # Keep the final timed draw. Save a float copy outside both timers.
            import numpy as np
            settings = scene.render.image_settings
            fmt, depth = settings.file_format, settings.color_depth
            exr = f"{out}/{stem}_{spp}spp.exr"
            try:
                settings.file_format = "OPEN_EXR"
                settings.color_depth = "32"
                bpy.data.images["Render Result"].save_render(exr, scene=scene)
                frame = bpy.data.images.load(exr, check_existing=False)
                try:
                    raw = np.empty(args["h"] * args["w"] * 4, dtype=np.float32)
                    frame.pixels.foreach_get(raw)
                    rgb = raw.reshape(args["h"], args["w"], 4)[::-1, :, :3].astype("<f4")
                    if not np.isfinite(rgb).all():
                        raise ValueError("invalid Cycles linear result")
                    rgb.tofile(f"{out}/{stem}_{spp}spp.f32")
                finally:
                    bpy.data.images.remove(frame)
                os.remove(exr)
            finally:
                settings.file_format = fmt
                settings.color_depth = depth
            info.update(threshold=scene.cycles.adaptive_threshold,
                        sample_cap=scene.cycles.samples, use_light_tree=scene.cycles.use_light_tree,
                        version=bpy.app.build_hash.decode(), denoise_gpu=scene.cycles.denoising_use_gpu)
        if audit:
            if transport != receipt(scene, prefs):
                raise ValueError("transport changed while timing")
            info.update(transport=transport, measured_ms=times.copy())
        times.sort()
        warm = times[len(times) // 2] if times else first
        print("CYCLESJSON " + json.dumps(dict(info, mode="still", scene=stem, w=args["w"], h=args["h"], spp=spp,
                                              denoiser=den, adaptive=scene.cycles.use_adaptive_sampling,
                                              first_ms=first, warm_ms=warm,
                                              png=f"{out}/{stem}_cycles_{spp}spp.png")), flush=True)
else:
    scene.cycles.samples = args["spp"]
    every = args.get("every", 10)
    per = []
    frames = list(range(scene.frame_start, scene.frame_end + 1))
    if args.get("only_every"):  # references: render just the frames that are compared
        frames = [f for f in frames if (f - scene.frame_start) % every == 0]
    t0 = time.perf_counter()
    for k, f in enumerate(frames):
        scene.frame_set(f)
        path = f"{out}/{stem}_cycles_f{f:03d}.png" if (f - scene.frame_start) % every == 0 else None
        per.append(render(path))
    total = (time.perf_counter() - t0) * 1e3
    s = sorted(per)
    print("CYCLESJSON " + json.dumps(dict(info, mode="anim", scene=stem, w=args["w"], h=args["h"], spp=args["spp"],
                                          denoiser=den, frames=len(frames), frame_start=scene.frame_start,
                                          frame_end=scene.frame_end, total_render_ms=sum(per),
                                          total_wall_ms=total, per_frame_median_ms=s[len(s) // 2],
                                          per_frame_first_ms=per[0])), flush=True)
