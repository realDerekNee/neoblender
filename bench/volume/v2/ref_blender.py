"""Render a short, independent linear Cycles batch. Blender 5.3 background only."""

import json, sys, time, os
from pathlib import Path
import bpy
import numpy as np

sys.path.insert(0, str(Path.cwd()))
from neoblender_bridge.compiler import compile_scene

src, dst, w, samples, index, total = sys.argv[sys.argv.index("--") + 1 :]
w, samples, index, total = map(int, (w, samples, index, total))
data = json.loads(Path(src).read_text())
os.environ["NB_VOLUME_CACHE"] = str(Path(dst).resolve() / "vdb")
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
# The R6 product baseline lives in its own namespace. Never append one
# preset to another preset's partial linear average.
r6 = os.getenv("NB_VOLUME_PROFILE") == "r6"
assert r6 == Path(dst).name.startswith("v7-port6-")
if r6:
    c.sample_clamp_indirect = 0
    c.blur_glossy = 0
    c.glossy_bounces = 8
    assert (c.sample_clamp_indirect, c.blur_glossy, c.glossy_bounces) == (0, 0, 8)
if os.getenv("NB_VOLUME_PROFILE") == "scene":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'integrated'))
    from scene_profile import CONTROLS, LIMITS, flag
    def profile():
        return {k:getattr(c,k) for k in CONTROLS+LIMITS+("caustics_reflective","caustics_refractive",
                                                        "min_light_bounces","min_transparent_bounces")}
    actual = profile()
    path = Path(os.environ["INTEGRATED_VOLUME_SETTINGS"])
    if path.exists():
        assert json.loads(path.read_text())["volume"] == actual
    else:
        path.write_text(json.dumps(dict(volume=actual),indent=2))
    print("VOLUME_PROFILE", flag(actual))
    if os.getenv("INTEGRATED_CAPTURE_ONLY") == "1":
        raise SystemExit(0)
c.use_adaptive_sampling = False
c.use_denoising = False
assert c.volume_bounces == data["environment"].get("volume_bounces", 0)
sc.render.resolution_x = w
sc.render.resolution_y = h = w * 9 // 16
sc.render.resolution_percentage = 100
sc.render.use_persistent_data = False
sc.render.dither_intensity = 0
fmt = sc.render.image_settings
fmt.file_format = "OPEN_EXR"
fmt.color_depth = "32"
fmt.color_mode = "RGB"
fmt.exr_codec = "NONE"
dst = Path(dst).resolve()
p = dst / f"sample{index:03d}.exr"
sc.render.filepath = str(p)


def draw(n, seed):
    c = bpy.context.scene.cycles
    c.samples = n
    c.seed = seed
    start = time.perf_counter()
    bpy.ops.render.render(write_still=True)
    return time.perf_counter() - start


seed = 117 + index * 7919
elapsed = draw(samples, seed)
im = bpy.data.images.load(str(p), check_existing=False)
buf = np.empty((h, w, 4), np.float32)
im.pixels.foreach_get(buf.ravel())
assert np.isfinite(buf).all() and buf[:, :, :3].max() > 0
np.save(dst / f"sample{index:03d}.npy", buf[:, :, :3])
base = draw(2, 15233)
cold = None
assert elapsed > base * 1.5, (elapsed, base)
p.unlink()
done = index + 1
stats = dict(
    i=index,
    seed=seed,
    samples=samples,
    cold=cold,
    base=base,
    seconds=elapsed,
    net=elapsed - base,
    mean=float(buf[:, :, :3].mean()),
    device=devices,
    view=sc.view_settings.view_transform,
    bounces=c.volume_bounces,
)
if r6:
    stats.update(indirect=c.sample_clamp_indirect, blur=c.blur_glossy, glossy=c.glossy_bounces)
if done == total or done in (1, total // 2):
    # The background render result cannot be trusted for readback. Read the actual
    # uncompressed EXR for every lease and combine scene-linear samples before AgX.
    avg = np.zeros((h, w, 3), np.float64)
    for j in range(done):
        avg += np.load(dst / f"sample{j:03d}.npy")
    buf[:, :, :3] = avg / done
    buf[:, :, 3] = 1
    result = bpy.data.images.new("Accumulation", width=w, height=h, alpha=True, float_buffer=True)
    result.pixels.foreach_set(buf.ravel())
    result.update()
    fmt.file_format = "PNG"
    fmt.color_depth = "8"
    fmt.color_mode = "RGB"
    fmt.compression = 5
    result.save_render(str(dst / f"reference-{samples*done}.png"), scene=sc)
    if done == total:
        np.save(dst / "mean.npy", buf[:, :, :3])
if os.getenv("NB_VOLUME_PROFILE") == "scene":
    assert actual == profile() and c.device == "GPU"
    stats["transport"] = actual
print("V2JSON " + json.dumps(stats), flush=True)
