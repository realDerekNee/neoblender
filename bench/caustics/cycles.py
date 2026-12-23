"""Inside Blender. Build linear, disjoint 8192-spp references and time persistent Cycles."""

import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

name, folder, stage, parts, *options = sys.argv[sys.argv.index("--") + 1 :]
dest = Path(folder)
dest.mkdir(parents=True, exist_ok=True)
s = bpy.context.scene
p = bpy.context.preferences.addons["cycles"].preferences
p.compute_device_type = "METAL"
p.get_devices()
for d in p.devices:
    d.use = d.type == "METAL"
devices = [d.name for d in p.devices if d.use]
assert devices
if hasattr(p, "metalrt"):
    p.metalrt = "ON"
s.render.engine = "CYCLES"
c = s.cycles
c.device = "GPU"
w, h = (1280, 720) if name == "perfume_glass" else (640, 360)
s.render.resolution_x = w
s.render.resolution_y = h
s.render.resolution_percentage = 100
s.render.use_persistent_data = True
s.render.dither_intensity = 0
s.render.image_settings.file_format = "PNG"
s.render.image_settings.color_depth = "8"
s.render.image_settings.compression = 0
c.use_adaptive_sampling = False
c.use_denoising = False
if name != "perfume_glass":
    c.seed = int(os.environ.get("CAUSTICS_REFERENCE_SEED", "117"))
if name == "water" and options != ["scene"]:
    c.blur_glossy = 0
    c.sample_clamp_indirect = 0
c.use_sample_subset = False
assert s.view_settings.view_transform == "AgX"
if options:
    assert options == ["scene"]
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrated"))
    from product_controls import receipt
    transport = receipt(s, p)
meta = {
    "scene": name,
    "device": "metal",
    "gpus": devices,
    "w": w,
    "h": h,
    "blender": bpy.app.version_string,
    "glossy": c.blur_glossy,
    "clamp": c.sample_clamp_indirect,
    "view": s.view_settings.view_transform,
}
if options:
    meta["transport"] = transport
print("CONFIG", meta, flush=True)


def render(path):
    s.render.filepath = str(path)
    t = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    ms = (time.perf_counter() - t) * 1000
    if options and receipt(s, p) != transport:
        raise RuntimeError("water transport changed")
    return ms


def output(**kw):
    print("ROW", json.dumps(dict(meta, seed=c.seed, **kw)), flush=True)


if stage.startswith("chunk"):
    offset = int(stage[5:])
    c.samples = 8192
    c.use_sample_subset = True
    c.sample_offset = offset
    c.sample_subset_length = 2048
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    path = dest / f"chunk_{offset:06}_2048.exr"
    ms = render(path)
    output(offset=offset, spp=2048, total_ms=ms, path=str(path))
elif stage == "combine":
    files = sorted(Path(parts).glob("chunk_*.exr"))
    assert len(files) == (8 if name == "perfume_glass" else 4)
    n = 8192 // len(files)
    acc = np.zeros((2, w * h * 4), dtype=np.float64)
    means = []
    for i, path in enumerate(files):
        assert path.name == f"chunk_{i * n:06}_{n}.exr"
        img = bpy.data.images.load(str(path), check_existing=False)
        assert tuple(img.size) == (w, h)
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        assert np.isfinite(px).all()
        means.append(float(px.reshape(-1, 4)[:, :3].mean()))
        acc[i // (len(files) // 2)] += px * 2 / len(files)
        bpy.data.images.remove(img)
    print("mean", means, flush=True)
    med = np.median(means)
    assert max(abs(med - np.asarray(means))) < 0.002 * med + 1e-4
    assert not np.array_equal(acc[0], acc[1])
    if "CAUSTICS_REFERENCE_SEED" in os.environ:
        # Blender stores pixels bottom-up. Keep linear light for energy validation only.
        np.save(dest / "linear.npy", acc.mean(axis=0).reshape(h, w, 4)[::-1, :, :3].astype("f4"))
    img = bpy.data.images.new("reference", w, h, alpha=True, float_buffer=True)
    for key, v in (("A", acc[0]), ("B", acc[1]), ("ref", acc.mean(axis=0))):
        img.pixels.foreach_set(v.astype(np.float32))
        img.save_render(str(dest / (key + ".png")), scene=s)
    output(
        spp=8192, means=means, denoise=False, adaptive=False, seed_source="eq5" if n == 1024 else str(c.seed)
    )
else:
    c.seed = int(os.environ.get("BENCH_CYCLES_SEED", "42"))
    # A continuous fixed-spp frame is timed independently of EXR construction.
    if stage != "raw":
        c.use_denoising = True
        c.denoiser = "OPENIMAGEDENOISE"
        if hasattr(c, "denoising_use_gpu"):
            c.denoising_use_gpu = True
        c.use_adaptive_sampling = True
        c.adaptive_threshold = float(stage)
        c.adaptive_min_samples = 0
    for spp in map(int, parts.split(",")):
        c.samples = spp
        path = dest / f"{spp}.png"
        times = []
        for _ in range(3):
            total = render(path)
            write = dest / "discard.png"
            t = time.perf_counter()
            bpy.data.images["Render Result"].save_render(str(write))
            ms = total - (time.perf_counter() - t) * 1000
            write.unlink()
            assert ms > 0
            times.append(ms)
        output(
            spp=spp,
            denoiser=c.denoiser if c.use_denoising else "none",
            adaptive=float(stage) if c.use_adaptive_sampling else False,
            ms=times,
            first_ms=times[0],
            warm_ms=max(times[1:]),
            png=str(path),
        )
