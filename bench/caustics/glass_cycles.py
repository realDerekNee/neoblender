"""Blender subprocess. Render native or HD without a sample-count switch, or combine equal linear EXRs."""

import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

name, dest, width, stage, arg = sys.argv[sys.argv.index("--") + 1 :]
dest = Path(dest)
dest.mkdir(parents=True, exist_ok=True)
if stage.startswith(("filmringcpu","filmcaskcpu")) and os.environ.get("NB_REFERENCE_PARENT")!=str(os.getppid()):
    raise RuntimeError("Use the shared FIFO reference runner")
w = int(width)
h = w * 9 // 16
scene = bpy.context.scene
r = scene.render
r.resolution_x = w
r.resolution_y = h
r.resolution_percentage = 100
r.use_persistent_data = True
r.dither_intensity = 0
r.engine = "CYCLES"
c = scene.cycles
if "product6" in dest.parts:
    c.glossy_bounces = 8
    c.max_bounces = c.transmission_bounces = 12
    c.diffuse_bounces = 4
    c.sample_clamp_direct = 0
    c.blur_glossy = 0
    c.sample_clamp_indirect = 0
if name == "water":
    c.blur_glossy = 0
    c.sample_clamp_indirect = 0
assert scene.view_settings.view_transform == "AgX"
meta = {
    "scene": name,
    "w": w,
    "h": h,
    "stage": stage,
    "version": bpy.app.version_string,
    "glossy_bounces": c.glossy_bounces,
    "max_bounces": c.max_bounces,
    "diffuse_bounces": c.diffuse_bounces,
    "transmission_bounces": c.transmission_bounces,
    "clamp": c.sample_clamp_indirect,
    "glossy": c.blur_glossy,
    "exposure": scene.view_settings.exposure,
    "look": scene.view_settings.look,
}


def png(path):
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
    r.image_settings.compression = 15
    return str(path)


# Original HD sensor and unmodified pixel filter. Dyadic crop includes
# all 71 signed profiles plus the full tangential averaging footprint.
patch = dict(x0=1020, x1=1320, y0=675, y1=1080)
if stage.startswith("prob"):
    # The complete 9 x 2 profile footprint fits in this dyadic sensor
    # border. Same lens, jitter, pixel filter and film positions.
    patch = dict(x0=1215, x1=1305, y0=810, y1=1080)
if stage in ("edgemean", "probmean", "probfirst", "problast"):
    assert w == 1920 and name == "water"
    sources = [json.loads((dest / f"{stage[:4]}{seed}.json").read_text()) for seed in arg.split("_")]
    assert len({m["seed"] for m in sources}) == len(sources) >= 2
    ww, hh = patch["x1"] - patch["x0"], patch["y1"] - patch["y0"]
    values = np.zeros(ww * hh * 4, np.float64)
    for m in sources:
        assert all(m[k] == meta[k] for k in ("w", "h", "version", "clamp", "glossy", "look", "exposure"))
        assert all(m[k] == val for k, val in patch.items())
        assert (m["spp"], m["count"], m["threshold"], m["denoise"]) == (8192, 8192, 0, False)
        img = bpy.data.images.load(str(dest / (m["stage"] + ".exr")), check_existing=False)
        assert tuple(img.size) == (ww, hh)
        f = np.empty_like(values, dtype=np.float32)
        img.pixels.foreach_get(f)
        assert np.isfinite(f).all() and f.reshape(-1, 4)[:, :3].mean() > 0
        values += f
    img = bpy.data.images.new("edge-linear", ww, hh, alpha=True, float_buffer=True)
    img.pixels.foreach_set((values / len(sources)).astype(np.float32))
    img.save_render(png(dest / (stage + ".png")), scene=scene)
    meta.update(**patch, sources=[m["stage"] for m in sources], spp=len(sources) * 8192)
elif stage.startswith("join"):
    # Two equal, disjoint groups. Average linear float films first, apply
    # the scene's view transform once. Never pool an adaptive and a fixed film.
    sources = [json.loads((dest / (key + ".json")).read_text()) for key in arg.split(",")]
    assert len({m["seed"] for m in sources}) == len(sources) >= 2
    side_caps, sides = [0,0], []
    sums = np.zeros((2, w * h * 4), np.float64)
    values = np.empty(w * h * 4, np.float32)
    means = []
    for j, m in enumerate(sources):
        assert all(m[k] == meta[k] for k in meta if k != "stage")
        assert all(m[k] == sources[0][k] for k in ("threshold", "denoise"))
        cpu_fill = (stage=="joinring" and m["stage"]=="filmringcpu") or (
            stage.startswith("joinwhisky") and name=="whisky" and m["stage"].startswith("filmcaskcpu"))
        if cpu_fill:
            assert m["cpu_only"] and not m["gpus"] and not m["timing_eligible"]
        assert m["count"] == m["spp"] and m["device"] == ("cpu" if cpu_fill else "metal") and not m["offset"]
        img = bpy.data.images.load(str(dest / (m["stage"] + ".exr")), check_existing=False)
        assert tuple(img.size) == (w, h)
        img.pixels.foreach_get(values)
        bpy.data.images.remove(img)
        assert np.isfinite(values).all()
        means.append(float(values.reshape(-1, 4)[:, :3].mean(dtype=np.float64)))
        # Equal draws alternate A/B. If a retired setting needs two
        # half-budget replacements, both fill the same original slot.
        side = int(side_caps[0] > side_caps[1])
        side_caps[side] += m["spp"]
        sides.append(side)
        sums[side] += values.astype(np.float64) * m["spp"]
    assert min(means) > 0 and abs(np.asarray(means) / np.median(means) - 1).max() < .01
    assert not np.array_equal(*sums)
    assert side_caps[0] == side_caps[1] > 0
    sums /= side_caps[0]
    meta.update(side_caps=side_caps, sides=sides)
    img = bpy.data.images.new("split-mean", w, h, alpha=True, float_buffer=True)
    for suffix, raw in (("A", sums[0]), ("B", sums[1]), ("", sums.mean(axis=0))):
        img.pixels.foreach_set(raw.astype(np.float32))
        img.save_render(png(dest / (stage + suffix + ".png")), scene=scene)
    meta.update(means=means, sources=[m["stage"] for m in sources], seeds=[m["seed"] for m in sources],
                spp=sum(m["spp"] for m in sources), sum_render_ms=sum(m["ms"] for m in sources),
                threshold=sources[0]["threshold"], denoise=sources[0]["denoise"])
elif stage == "combine":
    paths = [Path(x) for x in arg.split(",")]
    n = len(paths)
    assert n == 8
    sums = np.zeros((2, w * h * 4), np.float64)
    means = []
    for j, path in enumerate(paths):
        img = bpy.data.images.load(str(path), check_existing=False)
        assert tuple(img.size) == (w, h)
        v = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(v)
        assert np.isfinite(v).all()
        sums[j // (n // 2)] += v * (2 / n)
        means.append(float(v.reshape(-1, 4)[:, :3].mean()))
        bpy.data.images.remove(img)
    assert abs(np.asarray(means) / np.median(means) - 1).max() < 0.004
    assert not np.array_equal(sums[0], sums[1])
    img = bpy.data.images.new("linear", w, h, alpha=True, float_buffer=True)
    for key, raw in (("A", sums[0]), ("B", sums[1]), ("ref", sums.mean(0))):
        img.pixels.foreach_set(raw.astype(np.float32))
        img.save_render(png(dest / (key + ".png")), scene=scene)
        if w == 640:
            np.save(dest / (key + ".npy"), raw.reshape(h, w, 4)[::-1, :, :3].astype(np.float32))
    meta.update(means=means, sources=list(map(str, paths)), spp=16384 if w == 640 else 8192)
else:
    cpu_fill = stage == "filmringcpu" or stage.startswith("filmcaskcpu")
    if cpu_fill:
        assert w==1920 and bpy.app.background
        if stage=="filmringcpu":
            assert name=="ring" and arg=="1152_4400021_1x768"
        else:
            i = int(stage[len("filmcaskcpu"):])
            assert name=="whisky" and 1<=i<192 and arg==f"128_{8100037+1009*i}_0x768"
        c.device = "CPU"
        r.threads_mode = "FIXED"
        r.threads = 6 if name=="ring" else 4
        if hasattr(r, "compositor_device"):
            r.compositor_device = "CPU"
        if hasattr(c, "denoising_use_gpu"):
            c.denoising_use_gpu = False
        meta.update(cpu_only=True, timing_eligible=False, threads=r.threads)
        gpus = []
    else:
        pref = bpy.context.preferences.addons["cycles"].preferences
        pref.compute_device_type = "METAL"
        pref.get_devices()
        for d in pref.devices:
            d.use = d.type == "METAL"
        gpus = [d.name for d in pref.devices if d.use]
        assert gpus
        if hasattr(pref, "metalrt"):
            pref.metalrt = "ON"
        c.device = "GPU"
    tiers = {f"tier{k}": k for k in (512, 768, 1536, 2304, 3072, 4608, 6144)}
    strip = stage.startswith("strip")
    c.seed = (
        42 if strip or stage in tiers or stage == "adaptive42" or (stage == "adaptive" and w == 1920) else 117
    )
    c.use_sample_subset = False
    c.use_adaptive_sampling = False
    c.use_denoising = False
    # Render a new sample subset in a fresh process. Do not reuse the
    # persistent 32-spp dependency graph across a change of sample count.
    c.time_limit = 0
    c.samples = tiers.get(stage, 8192)
    if "x" in arg:
        arg, tile = arg.split("x")
        c.use_auto_tile = True
        c.tile_size = int(tile)
        meta["auto_tile"] = c.tile_size
    if stage.startswith("film"):
        assert "r7" in dest.parts and "product6" in dest.parts and meta["auto_tile"] in (256,384,512,768)
        samples, seed, adaptive = map(int, arg.split("_"))
        assert 0 < samples <= 2048 and seed > 0 and adaptive in (0, 1)
        assert name in ("ring", "whisky", "water") and not (adaptive and name != "ring")
        tiers[stage] = c.samples = samples
        c.seed = seed
        if adaptive:
            c.use_adaptive_sampling = True
            c.adaptive_threshold = 0.010
            c.adaptive_min_samples = 0
            c.use_denoising = True
            c.denoiser = "OPENIMAGEDENOISE"
            if hasattr(c, "denoising_use_gpu"):
                c.denoising_use_gpu = not cpu_fill
            if cpu_fill:
                assert c.device == "CPU" and not getattr(c, "denoising_use_gpu", False)
                meta.update(cpu_only=True, timing_eligible=False, threads=r.threads)
    elif stage.startswith(("edge", "prob")):
        assert w == 1920 and name == "water"
        c.seed = int(stage[4:])
        r.use_border = r.use_crop_to_border = True
        r.border_min_x, r.border_max_x = patch['x0'] / w, patch['x1'] / w
        r.border_min_y, r.border_max_y = 0, 1 - patch['y0'] / h
        meta.update(**patch)
    elif stage.startswith("band"):
        # Keep the original camera, pixel coordinates, and all 8192 samples.
        # Blender's border indexes start at the bottom. Fractions are dyadic.
        i = int(stage[4:])
        assert 0 <= i < 8 and h % 8 == 0
        r.use_border = True
        r.use_crop_to_border = True
        r.border_min_x, r.border_max_x = 0.0, 1.0
        r.border_min_y, r.border_max_y = i / 8, (i + 1) / 8
        meta.update(y0=h * (7 - i) // 8, y1=h * (8 - i) // 8)
    elif stage.startswith("part"):
        c.use_sample_subset = True
        c.sample_offset = int(arg)
        c.sample_subset_length = 1024
    elif stage in ("adaptive", "adaptive42") or stage in tiers or strip:
        if strip:
            # A diagnostic 8192 control. The denoiser has thirty extra
            # original pixels on each internal side; keep only the centre.
            i = int(stage[5:])
            assert w == 1920 and 0 <= i < 8
            x0, x1 = max(0, 240 * i - 30), min(w, 240 * (i + 1) + 30)
            r.use_border = True
            r.use_crop_to_border = True
            r.border_min_x, r.border_max_x = x0 / w, x1 / w
            r.border_min_y, r.border_max_y = 0.0, 1.0
            meta.update(x0=x0, x1=x1)
        c.use_adaptive_sampling = True
        c.adaptive_threshold = float(arg)
        c.adaptive_min_samples = 0
        c.use_denoising = True
        c.denoiser = "OPENIMAGEDENOISE"
        if hasattr(c, "denoising_use_gpu"):
            c.denoising_use_gpu = True
    else:
        assert stage == "full"
    r.filepath = str(dest / stage)
    scene.update_tag()
    bpy.context.view_layer.update()
    meta["persistent_warmup"] = False
    start = time.perf_counter()
    if cpu_fill:
        assert c.device == "CPU" and not getattr(c, "denoising_use_gpu", False)
        if name=="whisky":
            assert not c.use_denoising and not c.use_adaptive_sampling and c.samples==128
    result = bpy.ops.render.render(write_still=False)
    ms = (time.perf_counter() - start) * 1000
    if "FINISHED" not in result or c.samples != tiers.get(stage, 8192):
        raise RuntimeError("incomplete Cycles reference")
    if not c.use_adaptive_sampling and ms < (1500 if stage.startswith(("part", "band", "prob", "film")) else 3000):
        raise RuntimeError("Unexpectedly short reference")
    img = bpy.data.images["Render Result"]
    if stage.startswith(("part", "edge", "prob", "film")):
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        img.save_render(str(dest / (stage + ".exr")), scene=scene)
    if not stage.startswith(("part", "film")):
        img.save_render(png(dest / (stage + ".png")), scene=scene)
    meta.update(
        device="cpu" if cpu_fill else "metal",
        gpus=gpus,
        spp=c.samples,
        offset=int(arg) if stage.startswith("part") else 0,
        count=1024 if c.use_sample_subset else c.samples,
        ms=ms,
        seed=c.seed,
        threshold=c.adaptive_threshold if c.use_adaptive_sampling else 0,
        denoise=c.use_denoising,
    )
print("RECORD", json.dumps(meta), flush=True)
