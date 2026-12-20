"""Measure a small film border including Cycles' named passes. No performance claims."""

import sys, time, json, os
from pathlib import Path
import bpy, numpy as np, OpenImageIO as oiio

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

jobs = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
start = time.monotonic()
span = 0
for j, (name, x, y, spp, seed, target) in enumerate(jobs):
    if j and time.monotonic() - start + max(6, span * 1.3) > 38:
        break
    then = time.monotonic()
    folder = Path(target).resolve().parent
    src = Path("target/vol2/hero") / name
    os.environ["NB_VOLUME_CACHE"] = str((src / "vdb").resolve())
    compile_scene(json.loads((src / "scene.json").read_text()))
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
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.seed = seed
    c.samples = spp
    r = sc.render
    r.resolution_x = 1920
    r.resolution_y = 1080
    r.resolution_percentage = 100
    r.use_persistent_data = True
    r.dither_intensity = 0
    r.use_border = True
    r.use_crop_to_border = True
    r.border_min_x = (x - 10 + 0.25) / 1920
    r.border_max_x = (x + 22 + 0.25) / 1920
    r.border_min_y = 1 - (y + 22 - 0.25) / 1080
    r.border_max_y = 1 - (y - 10 - 0.25) / 1080
    vl = sc.view_layers[0]
    for kind in ("glossy", "transmission", "diffuse", "volume"):
        for part in ("direct", "indirect", "color"):
            prop = f"use_pass_{kind}_{part}"
            for a in [vl, vl.cycles]:
                if hasattr(a, prop):
                    setattr(a, prop, True)
    fmt = r.image_settings
    fmt.media_type = "MULTI_LAYER_IMAGE"
    fmt.file_format = "OPEN_EXR_MULTILAYER"
    fmt.color_depth = "32"
    fmt.exr_codec = "NONE"
    path = folder / "window.exr"
    r.filepath = str(path)
    result = bpy.ops.render.render(write_still=True)
    assert "FINISHED" in result
    inp = oiio.ImageInput.open(str(path))
    chunks = []
    names = []
    while inp.seek_subimage(len(chunks), 0):
        names.extend(inp.spec().channelnames)
        chunks.append(inp.read_image(len(chunks), 0, 0, inp.spec().nchannels, oiio.FLOAT))
    data = np.concatenate(chunks, axis=2)
    inp.close()
    assert data.shape[:2] == (32, 32) and np.isfinite(data).all(), data.shape
    np.savez(target, data=data, names=names)
    span = max(span, time.monotonic() - then)
    print("FILM", target, spp, seed, round(span, 3), flush=True)
