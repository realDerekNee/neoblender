"""One untimed Cycles film, launched only by product_visual.py inside a Studio ticket."""
import hashlib
import json
from pathlib import Path
import sys

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench/unified"))
from blender_job import cycles_policy, load, require, view


def render(job):
    require(bpy.app.version_string == "5.3.0" and bpy.app.build_hash.decode() == "02f0899d78e3"
            and job["task"] == "visual" and job["cycles_protocol"] == cycles_policy.POLICY,
            "unexpected visual worker settings")
    scene = load(job)
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for device in prefs.devices:
        device.use = device.type == "METAL"
    prefs.metalrt = "ON"
    r, c = scene.render, scene.cycles
    r.engine = "CYCLES"
    r.use_persistent_data = True
    c.device = "GPU"
    c.samples, c.seed, c.use_animated_seed, c.time_limit = job["cycles"], job["seed"], False, 0
    sampling = cycles_policy.configure(scene, False)
    fmt = r.image_settings
    fmt.file_format, fmt.color_mode, fmt.color_depth, fmt.exr_codec = "OPEN_EXR", "RGB", "32", "NONE"

    def controls():
        devices = [d.name for d in prefs.devices if d.use]
        require(devices and all(d.type == "METAL" for d in prefs.devices if d.use)
                and r.engine == "CYCLES" and cycles_policy.receipt(scene, False) == sampling
                and (c.samples, c.seed, c.use_animated_seed, c.time_limit) == (job["cycles"], job["seed"], False, 0),
                "unexpected device, samples or denoising")
        transport = dict(saved={k: getattr(c, k) for k in job["saved"]}, view=view(scene), devices=devices,
                         rt=prefs.metalrt, backend=c.device, persistent=r.use_persistent_data,
                         res=[r.resolution_x, r.resolution_y])
        require(transport == job["transport"], "Cycles transport differs from reference")
        return transport

    controls()
    require(bpy.ops.render.render(write_still=False) == {"FINISHED"}, "incomplete visual frame")
    transport = controls()
    dst = Path(job["dest"])
    exr = str(dst.with_suffix(".exr"))
    bpy.data.images["Render Result"].save_render(exr, scene=scene)
    image = bpy.data.images.load(exr, check_existing=False)
    w, h = job["size"]
    rgba = np.empty((h, w, 4), np.float32)
    image.pixels.foreach_get(rgba.ravel())
    rgb = np.ascontiguousarray(rgba[::-1, :, :3], dtype="<f4")
    require(np.isfinite(rgb).all() and rgb.max() > 0, "invalid RGB")
    with dst.open("xb") as f:
        rgb.tofile(f)
    Path(exr).unlink()
    return dict(transport=transport, sampling=sampling, rgb_sha256=hashlib.sha256(rgb).hexdigest(),
                sample_range=[c.seed, c.samples, 0, c.samples], denoised=c.use_denoising,
                adaptive=c.use_adaptive_sampling, threshold=c.adaptive_threshold)


if __name__ == "__main__":
    print("RESULT", json.dumps(render(json.loads(sys.argv[-1]))), flush=True)
