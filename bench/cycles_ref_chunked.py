"""Chunked, resumable Cycles reference render (runs inside Blender):

  blender -b scene.blend --python bench/cycles_ref_chunked.py -- <json args>

json args: {"out": png_path, "w": W, "h": H, "spp": total, "chunk": per_chunk, "device": "METAL"|"OPTIX"|"CPU",
            "work": dir_for_chunk_exrs, "pause_file": optional path, "frame": optional}

Splits `spp` into chunks of `chunk` samples using Cycles' sample offset (the same sample sequence as one
contiguous render), writes each chunk as a linear EXR (skipped when already present, so a GPU reset or a
kill only loses the current chunk), averages them and saves the AgX display PNG through the scene's own
colour management. No denoiser, no adaptive sampling. While `pause_file` exists the script waits between
chunks, so timing runs on the same GPU can have it idle. Prints one CYCLESJSON line.
"""

import json
import os
import sys
import time

import bpy
import numpy as np

args = json.loads(sys.argv[sys.argv.index("--") + 1])
scene = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
dev = args.get("device", "METAL")
if dev != "CPU":
    prefs.compute_device_type = dev
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == dev
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU" if dev == "CPU" else "GPU"
scene.render.resolution_x = args["w"]
scene.render.resolution_y = args["h"]
scene.render.resolution_percentage = 100
scene.cycles.use_denoising = False
scene.cycles.use_adaptive_sampling = False
if "frame" in args:
    scene.frame_set(int(args["frame"]))

audit = args.get("integration_audit", False)
if audit:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "integrated"))
    from product_controls import configure, receipt
    transport = configure(scene, prefs)

total, chunk = int(args["spp"]), int(args["chunk"])
work = args["work"]
os.makedirs(work, exist_ok=True)
if audit and os.listdir(work):
    raise RuntimeError("audit reference needs fresh chunks")
t_render = 0.0
paths = []
for i, off in enumerate(range(0, total, chunk)):
    n = min(chunk, total - off)
    path = os.path.join(work, f"chunk_{off:06d}_{n}.exr")
    paths.append((path, n))
    if os.path.exists(path):
        continue
    pf = args.get("pause_file")
    if pf and os.path.exists(pf):
        open(pf + ".idle", "w").close()  # tells the timing script the GPU is free
        while os.path.exists(pf):
            time.sleep(1)
        if os.path.exists(pf + ".idle"):
            os.remove(pf + ".idle")
    # Blender 5.x applies sample_offset only with use_sample_subset; without it every chunk renders the same
    # first n samples (the averaged "reference" would silently be n spp).
    scene.cycles.samples = total
    scene.cycles.use_sample_subset = True
    scene.cycles.sample_offset = off
    scene.cycles.sample_subset_length = n
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.image_settings.exr_codec = "ZIP"
    scene.render.filepath = path + ".tmp.exr"
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    t_render += time.perf_counter() - t
    if audit and (receipt(scene, prefs) != transport or not scene.cycles.use_sample_subset
                  or scene.cycles.sample_offset != off or scene.cycles.sample_subset_length != n
                  or scene.cycles.samples != total):
        raise ValueError("changed transport or sample range")
    os.replace(path + ".tmp.exr", path)
    print(f"chunk {off}+{n} {time.perf_counter() - t:.1f}s", flush=True)

acc = None
means = []
for path, n in paths:
    img = bpy.data.images.load(path, check_existing=False)
    px = np.empty(len(img.pixels), dtype=np.float32)
    img.pixels.foreach_get(px)
    means.append(float(px.reshape(-1, 4)[:, :3].mean()))
    acc = px.astype(np.float64) * n if acc is None else acc + px.astype(np.float64) * n
    bpy.data.images.remove(img)
# A GPU reset can leave a chunk that rendered only partly (seen: 0.3-1.6% darker than its siblings). Equal-size
# chunks of a converging render agree far closer than that, so drop outliers and fail; the retry re-renders them.
if len(paths) >= 4:
    med = float(np.median(means))
    bad = [p for (p, n), m in zip(paths, means) if n == chunk and abs(m - med) > 0.002 * abs(med) + 1e-4]
    if bad:
        if not audit:
            for p in bad:
                os.remove(p)
        raise RuntimeError(f"rejected {len(bad)} inconsistent chunk(s): {[os.path.basename(p) for p in bad]}")
acc /= total
extra = {}
if audit:
    rgb = acc.reshape(args["h"], args["w"], 4)[::-1, :, :3].astype("<f4")
    if not np.isfinite(rgb).all() or len(set(means)) != len(paths):
        raise ValueError("non-finite or duplicate reference samples")
    np.save(os.path.splitext(args["out"])[0] + ".npy", rgb)
    extra.update(transport=transport, chunk_means=means, mean=float(rgb.mean(dtype=np.float64)))
out = bpy.data.images.new("nb_ref_avg", args["w"], args["h"], alpha=True, float_buffer=True)
out.pixels.foreach_set(acc.astype(np.float32))
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_depth = "8"
scene.render.image_settings.compression = 0
out.save_render(args["out"], scene=scene)
print("CYCLESJSON " + json.dumps({**extra, "device": dev, "blender": bpy.app.version_string, "mode": "still", "w": args["w"],
                                  "h": args["h"], "spp": total, "chunks": len(paths), "denoiser": "NONE",
                                  "adaptive": False, "first_ms": t_render * 1e3, "warm_ms": t_render * 1e3,
                                  "png": args["out"]}), flush=True)
