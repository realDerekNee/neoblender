"""Independent Blender baseline, original unmodified shaders, geometry and camera."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import job, out, r, sc

r.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
devices = [d.name for d in prefs.devices if d.use]
assert devices
if hasattr(prefs, "metalrt"):
    prefs.metalrt = "ON"
c = sc.cycles
c.device = "GPU"


def transport():
    return [c.sample_clamp_direct, c.sample_clamp_indirect, c.blur_glossy]


original = transport()
profile = job["profile"]
if profile == "audit":
    c.sample_clamp_direct = c.sample_clamp_indirect = c.blur_glossy = 0
    c.glossy_bounces = c.max_bounces
def bounces():
    return [c.max_bounces, c.glossy_bounces, c.diffuse_bounces, c.transmission_bounces,
            c.volume_bounces, c.transparent_max_bounces]


path_limits = bounces()
depth = path_limits[:2]
if profile in ("physical", "no-indirect"):
    c.sample_clamp_indirect = 0
if profile in ("physical", "no-glossy"):
    c.blur_glossy = 0
effective = transport()
r.use_persistent_data = True
r.image_settings.file_format = "PNG"
r.image_settings.color_mode = "RGB"
r.image_settings.color_depth = "8"
c.samples = job["spp"]
# Classroom's SceneAction keys cycles.seed to 1 at frame 1. Keep geometry
# animation intact, but do not let the evaluated graph overwrite our seed.
if sc.animation_data and sc.animation_data.action:
    for layer in sc.animation_data.action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    if curve.data_path == "cycles.seed":
                        curve.mute = True
c.seed = job["seed"]
c.use_animated_seed = False
c.time_limit = 0
c.use_adaptive_sampling = False
c.use_denoising = not job["ref"]
c.denoiser = "OPENIMAGEDENOISE"
c.denoising_use_gpu = True
for layer in sc.view_layers:
    layer.samples = 0

probe = job.get("probe", False)
if probe:
    import OpenEXR

    if job.get("no_walk"):
        changed = []
        for mat in bpy.data.materials:
            if not mat.node_tree:
                continue
            for n in mat.node_tree.nodes:
                if n.type != "BSDF_PRINCIPLED":
                    continue
                weight = n.inputs["Subsurface Weight"]
                if not weight.is_linked and weight.default_value > 0:
                    changed.append(mat.name)
                    weight.default_value = 0
        print("NO_WALK", changed, flush=True)
    if job.get("pattern", "scene") != "scene":
        if job["pattern"] == "SOBOL_BURLEY":
            # Expose the debug enum only in this factory-startup background process.
            bpy.context.preferences.view.show_developer_ui = True
            bpy.context.preferences.experimental.use_cycles_debug = True
        c.sampling_pattern = job["pattern"]
        assert c.sampling_pattern == job["pattern"]
    if job.get("mute_light"):
        for lamp in bpy.data.lights:
            if lamp.type == job["mute_light"]:
                lamp.energy = 0
    if job.get("no_lamp_mis"):
        for lamp in bpy.data.lights:
            lamp.cycles.use_multiple_importance_sampling = False
    print(
        "DIRECT",
        c.direct_light_sampling_type,
        "LAMP_MIS",
        [(light.name, light.cycles.use_multiple_importance_sampling) for light in bpy.data.lights],
        flush=True,
    )
    print("SEQUENCE", c.sampling_pattern, flush=True)
    if job.get("tree") != "scene":
        c.use_light_tree = job["tree"] == "on"
    if job["diffuse"] is not None:
        c.diffuse_bounces = job["diffuse"]
    for layer in sc.view_layers:
        layer.cycles.denoising_store_passes = True
        layer.use_pass_diffuse_direct = layer.use_pass_diffuse_indirect = True
        layer.use_pass_glossy_direct = layer.use_pass_glossy_indirect = True
    if hasattr(r.image_settings, "media_type"):
        r.image_settings.media_type = "MULTI_LAYER_IMAGE"
    else:
        r.image_settings.file_format = "OPEN_EXR_MULTILAYER"

    r.image_settings.color_mode = "RGBA"
    r.image_settings.color_depth = "32"
    r.image_settings.exr_codec = "ZIP"
    print(
        "PROBE",
        c.use_light_tree,
        c.diffuse_bounces,
        c.denoising_input_passes,
        c.denoising_prefilter,
        flush=True,
    )
total = np.zeros((r.resolution_y, r.resolution_x, 4), np.float64)
ladder = job.get("ladder")
if ladder is not None:
    # Two disjoint, equally sized streams. Do not average developed images.
    if not job["ref"] or probe or job["runs"] != 1 or not 0 < job["spp"] <= 32:
        raise ValueError("expected short raw reference chunks")
    if not 2 <= job["chunks"] <= 16 or job["chunks"] % 2:
        raise ValueError("expected pairs of independent samples")
    sums = np.zeros((2, *total.shape[:2], 3), dtype="<f8")
    if ladder["offset"]:
        sums = np.fromfile(out / ladder["previous"], dtype="<f8").reshape(sums.shape)
times = []
seen = set()
previous_plane = previous_pixels = None
seeds = []
chunks = job.get("chunks", 1)
for i in range(job["runs"] * chunks):
    c.seed = job["seed"] + i if job["ref"] else job["seed"]
    if probe:
        c.seed = job["seed"] + 41 * i
    if job["ref"]:
        sc.update_tag()
    seeds.append(c.seed)
    start = time.perf_counter()
    if bpy.ops.render.render() != {"FINISHED"}:
        raise RuntimeError("Cycles did not finish")
    times.append((time.perf_counter() - start) * 1000)
    if effective != transport() or path_limits != bounces():
        raise RuntimeError("scene overrode clamp or glossy settings")
    if c.seed != seeds[-1] or c.samples != job["spp"] or c.use_denoising == job["ref"]:
        raise RuntimeError("scene overrode benchmark settings")
    if probe:
        tmp = out / ("probe-" + str(i) + ".exr")
        bpy.data.images["Render Result"].save_render(str(tmp), scene=sc)
        with OpenEXR.File(str(tmp), separate_channels=True) as exr:
            channels = exr.channels()
            print("CHANNELS", list(channels))

            def plane(name, letters="RGB", channels=channels):
                keys = [
                    next(key for key in channels if key.endswith("." + name + "." + letter))
                    for letter in letters
                ]
                return np.stack([channels[key].pixels for key in keys], axis=-1).astype("<f4")

            with (out / (job["tag"] + "-" + str(i) + ".aov")).open("wb") as f:
                np.array([r.resolution_x, r.resolution_y], "<u4").tofile(f)
                for a in [plane("Combined"), plane("Denoising Albedo"), plane("Denoising Normal", "XYZ")]:
                    assert np.isfinite(a).all()
                    a.tofile(f)
        tmp.unlink()
        time.sleep(max(0.5, times[-1] / 1000))
    if not job["ref"] and i == 0:
        bpy.data.images["Render Result"].save_render(str(out / (job["tag"] + ".png")), scene=sc)
        file_to_png_ms = (time.time_ns() - int(os.environ["NB_BENCH_LAUNCH_NS"])) / 1e6
    if job.get("capture_linear") and i + 1 == job["runs"]:
        assert chunks == 1 and not probe and not job["ref"]
        tmp = out / (job["tag"] + ".exr")
        fmt, depth_bits = r.image_settings.file_format, r.image_settings.color_depth
        try:
            r.image_settings.file_format = "OPEN_EXR"
            r.image_settings.color_depth = "32"
            bpy.data.images["Render Result"].save_render(str(tmp), scene=sc)
            im = bpy.data.images.load(str(tmp), check_existing=False)
            values = np.empty(total.size, np.float32)
            im.pixels.foreach_get(values)
            if not np.isfinite(values).all():
                raise ValueError("invalid timed pixels")
            values.reshape(total.shape)[::-1, :, :3].astype("<f4").tofile(out / (job["tag"] + ".f32"))
            bpy.data.images.remove(im)
            tmp.unlink()
        finally:
            r.image_settings.file_format = fmt
            r.image_settings.color_depth = depth_bits
    if not job["ref"] and job["height"] > 540:
        time.sleep(max(0.35, times[-1] / 1000))
    if chunks > 1:
        # Render Result has no accessible pixels in background Blender. Read its
        # unclipped scene-linear float EXR, not a display-transformed PNG.
        tmp = out / "chunk.exr"
        r.image_settings.file_format = "OPEN_EXR"
        r.image_settings.color_depth = "32"
        bpy.data.images["Render Result"].save_render(str(tmp), scene=sc)
        im = bpy.data.images.load(str(tmp), check_existing=False)
        values = np.empty(total.size, np.float32)
        im.pixels.foreach_get(values)
        pixels = hashlib.sha256(values).digest()
        if pixels in seen or not np.all(np.isfinite(values)):
            raise RuntimeError("duplicate or invalid reference chunk")
        # A stale evaluated seed can reproduce the same path sequence
        # while changing the least significant EXR bits.
        plane_check = values[::251]
        if previous_plane is not None and np.allclose(plane_check, previous_plane, rtol=1e-5, atol=1e-6):
            if np.allclose(values, previous_pixels, rtol=1e-5, atol=1e-6):
                raise RuntimeError("near-identical path samples in reference")
        previous_plane = plane_check
        previous_pixels = values
        seen.add(pixels)
        if ladder is not None:
            sums[i % 2] += values.reshape(total.shape)[:, :, :3]
        else:
            total += values.reshape(total.shape)
        bpy.data.images.remove(im)
        tmp.unlink()
        time.sleep(max(0.4, times[-1] / 1000 if i else 1.0))
if ladder is not None:
    sums.tofile(out / "next.linear")
    if ladder["develop"]:
        im = bpy.data.images.new("mean", width=r.resolution_x, height=r.resolution_y, float_buffer=True)
        total[:, :, 3] = 1
        r.image_settings.file_format = "PNG"
        r.image_settings.color_depth = "8"
        for label, values in zip("AB", sums):
            total[:, :, :3] = values / (ladder["offset"] + chunks // 2)
            im.pixels.foreach_set(total.astype(np.float32).ravel())
            im.save_render(str(out / f"next-{label}.png"), scene=sc)
elif chunks > 1:
    if job["parts"] > 1:
        # Atomic per-batch checkpoints. Release the GPU lease on exit.
        path = lambda k: out / f"{job['tag']}.{k}.linear"
        total.tofile(path(job["part"]))
        if job["part"] + 1 == job["parts"]:
            for k in range(job["part"]):
                total += np.fromfile(path(k), dtype=np.float64).reshape(total.shape)
            chunks *= job["parts"]
    im = bpy.data.images.new("mean", width=r.resolution_x, height=r.resolution_y, float_buffer=True)
    im.pixels.foreach_set((total / chunks).astype(np.float32).ravel())
    r.image_settings.file_format = "PNG"
    r.image_settings.color_depth = "8"
else:
    im = bpy.data.images["Render Result"]
if ladder is None and job["ref"] and not probe and job["part"] + 1 == job["parts"]:
    im.save_render(str(out / (job["tag"] + ".png")), scene=sc)
print(
    "RESULT "
    + json.dumps(
        dict(
            device=devices,
            applied_profile=profile,
            source_controls=original,
            controls=effective,
            transport_depth=depth,
            path_limits=path_limits,
            seeds=seeds,
            ms=times,
            blender=bpy.app.version_string,
            frame=sc.frame_current,
            exposure=sc.view_settings.exposure,
            width=r.resolution_x,
            height=r.resolution_y,
            denoise=c.use_denoising,
            file_to_png_ms=None if job["ref"] else file_to_png_ms,
        )
    )
)
