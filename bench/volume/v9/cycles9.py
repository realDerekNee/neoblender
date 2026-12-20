"""Capture OIDN and the actual noisy pass of one Cycles render. No reference pixels."""

from pathlib import Path
import os, json, sys, time, gzip
import bpy, numpy as np, OpenImageIO as oiio, PyOpenColorIO as ocio

sys.path[:0] = [str(Path.cwd()), str(Path("bench/volume/v9"))]
from neoblender_bridge.compiler import compile_scene
from mix9 import preserve
from border9 import boxes, extend, highlight_band

clock = time.perf_counter
processor = (
    ocio.Config.CreateFromFile(
        str(Path(bpy.utils.resource_path("LOCAL")) / "datafiles/colormanagement/config.ocio")
    )
    .getProcessor(ocio.ROLE_SCENE_LINEAR, "sRGB", "AgX", ocio.TRANSFORM_DIR_FORWARD)
    .getDefaultCPUProcessor()
)


def display(a):
    rgb = np.ascontiguousarray(a, dtype=np.float32).copy()
    processor.applyRGB(rgb)
    return np.rint(rgb.clip(0, 1) * 255).astype(np.uint8)


def save(p, rgb):
    im = oiio.ImageOutput.create(str(p))
    spec = oiio.ImageSpec(rgb.shape[1], rgb.shape[0], 3, oiio.UINT8)
    spec.attribute("png:compressionLevel", 1)
    assert im.open(str(p), spec) and im.write_image(rgb)
    im.close()


def readback(sc, out):
    f = out / "layers.exr"
    bpy.data.images["Render Result"].save_render(str(f.resolve()), scene=sc)
    inp = oiio.ImageInput.open(str(f))
    groups = {}
    j = 0
    while inp.seek_subimage(j, 0):
        names = inp.spec().channelnames
        print("passes", names, flush=True)
        for index, k in enumerate(names):
            if k.endswith(".R"):
                name = k.rsplit(".", 2)[-2]
                if name in ("Combined", "Noisy Image"):
                    groups[name] = inp.read_image(j, 0, index, index + 3, oiio.FLOAT)
        j += 1
    inp.close()
    f.unlink()
    return groups


def draw(r):
    src = Path(r["src"])
    out = Path(r["out"])
    cap = r["cap"]
    threshold = r["threshold"]
    seed = r["seed"]
    probe = r["probe"]
    out.mkdir(exist_ok=True, parents=True)
    start = clock()
    os.environ["NB_VOLUME_CACHE"] = str((src.parent / "vdb").resolve())
    compile_scene(json.loads(src.read_text()))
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
    sc.render.dither_intensity = 0
    c = sc.cycles
    c.device = "GPU"
    c.seed = seed
    c.samples = cap
    keys = (
        "sample_clamp_direct",
        "sample_clamp_indirect",
        "blur_glossy",
        "max_bounces",
        "diffuse_bounces",
        "glossy_bounces",
        "transmission_bounces",
        "transparent_max_bounces",
        "volume_bounces",
        "caustics_reflective",
        "caustics_refractive",
    )
    saved = json.loads(Path("target/vol8/saved.json").read_text())["perfume"]["cycles"]
    assert all(getattr(c, k) == saved[k] for k in keys)
    c.use_adaptive_sampling = threshold > 0
    if threshold:
        c.adaptive_threshold = threshold
    c.adaptive_min_samples = 8
    c.use_denoising = True
    c.denoiser = "OPENIMAGEDENOISE"
    c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.denoising_quality = "HIGH"
    c.denoising_prefilter = "ACCURATE"
    c.denoising_use_gpu = True
    sc.view_layers[0].cycles.use_denoising = True
    rd = sc.render
    rd.resolution_x = 1920
    rd.resolution_y = 1080
    rd.resolution_percentage = 100
    rd.use_persistent_data = True
    rd.use_border = rd.use_crop_to_border = False
    if probe:
        rd.use_border = rd.use_crop_to_border = True
        rd.border_min_x = 864.25 / 1920
        rd.border_max_x = 1120.25 / 1920
        rd.border_min_y = 1 - 671.75 / 1080
        rd.border_max_y = 1 - 287.75 / 1080
    fmt = rd.image_settings
    fmt.media_type = "MULTI_LAYER_IMAGE"
    fmt.file_format = "OPEN_EXR_MULTILAYER"
    fmt.color_depth = "32"
    fmt.exr_codec = "NONE"
    assert sc.view_settings.view_transform == "AgX"
    t0 = clock()
    if r.get("replay"):
        # Diagnostic only. This uses another render's two Cycles passes,
        # never the reference. Gate9 forbids timing these previews.
        cache = Path(r["replay"])
        with cache.open("rb") if cache.is_file() else gzip.open(str(cache) + ".gz", "rb") as file:
            with np.load(file) as data:
                raw, clean = data["raw"], data["clean"]
        t1 = t0
    else:
        assert "FINISHED" in bpy.ops.render.render(write_still=False)
        t1 = clock()
        groups = readback(sc, out)
        if len(groups) != 2:
            print("LAYERS FAILED", list(groups), flush=True)
            return False
        raw, clean = groups["Noisy Image"], groups["Combined"]
    assert (
        raw.shape == clean.shape
        and raw.shape[:2] == ((384, 256) if probe else (1080, 1920))
        and np.isfinite(raw).all()
    )
    t2 = clock()
    focus = r.get("focus", 0)
    regions = []
    if focus:
        assert not probe
        aligned = clean.copy()
        c.use_denoising = False
        c.use_adaptive_sampling = False
        c.samples = focus
        c.seed = seed + 827
        rd.use_border = rd.use_crop_to_border = True
        for x, y, u, v in boxes(raw, clean):
            start_crop = clock()
            rd.border_min_x = (x + 0.25) / 1920
            rd.border_max_x = min(1.0, (u + 0.25) / 1920)
            rd.border_min_y = 1 - (v - 0.25) / 1080
            rd.border_max_y = min(1.0, 1 - (y - 0.25) / 1080)
            assert "FINISHED" in bpy.ops.render.render(write_still=False)
            p = readback(sc, out)["Combined"]
            assert np.isfinite(p).all()
            if r.get("soft"):
                previous = clean[y:v, x:u]
                p = previous + (p - previous) * highlight_band(p)
            extend(aligned, p, (x, y, u, v))
            regions.append([x, y, u, v, clock() - start_crop])
    else:
        aligned = preserve(raw, clean)
    t3 = clock()
    film = display(aligned)
    t4 = clock()
    save(out / "mix.png", film)
    t5 = clock()
    save(out / "oidn.png", display(clean))
    if r.get("study") and not probe and cap <= 128 and not r.get("focus"):
        np.savez(out / "pilot.npz", raw=raw, clean=clean)
    if r.get("study"):
        save(out / "noisy.png", display(raw))
        np.savez(
            out / "line.npz",
            raw=raw if probe else raw[288:672, 864:1120],
            clean=clean if probe else clean[288:672, 864:1120],
        )
    print(
        "C9 "
        + json.dumps(
            dict(
                **r,
                settings={k: getattr(c, k) for k in keys},
                device=devices,
                regions=regions,
                setup=t0 - start,
                render=t1 - t0,
                exr=t2 - t1,
                mix=t3 - t2,
                agx=t4 - t3,
                png=t5 - t4,
                elapsed=t4 - t0
            )
        ),
        flush=True,
    )
    return True


jobs = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
started = clock()
worst = 0
for j, r in enumerate(jobs):
    if j and clock() - started + worst * 1.18 > 40:
        break
    begin = clock()
    if not draw(r):
        break
    worst = max(worst, clock() - begin)
