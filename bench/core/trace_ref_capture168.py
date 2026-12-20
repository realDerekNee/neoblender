"""Blender subprocess. Run under the official FIFO only, without denoising."""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import bpy
import numpy as np


def verify(job):
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == job["owner"]


def main(job):
    verify(job)
    target = Path(job["out"])
    bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False)
    s = bpy.context.scene
    s.frame_set(s.frame_start)
    s.render.engine = "CYCLES"
    c = s.cycles
    pref = bpy.context.preferences.addons["cycles"].preferences
    pref.compute_device_type = "METAL"
    pref.get_devices()
    for dev in pref.devices:
        dev.use = dev.type == "METAL"
    names = [dev.name for dev in pref.devices if dev.use]
    assert names and all("Apple M4 Pro" in n for n in names)
    if hasattr(pref, "metalrt"):
        pref.metalrt = "ON"
    c.device = "GPU"
    s.render.use_persistent_data = True
    s.render.resolution_x = w = job["w"]
    s.render.resolution_y = h = job["h"]
    s.render.resolution_percentage = 100
    s.render.use_border = False
    s.render.dither_intensity = 0
    s.render.image_settings.file_format = "OPEN_EXR"
    s.render.image_settings.color_depth = "32"
    s.render.image_settings.color_mode = "RGB"
    s.render.image_settings.exr_codec = "NONE"
    dst = target / "partial.exr"
    s.render.filepath = str(dst)
    controls = job["settings"]
    original = {k: getattr(c, k) for k in controls}
    for k, v in controls.items():
        setattr(c, k, v)
    assert (
        s.camera.data.lens == job["lens"]
        and s.view_settings.view_transform == job["view"]
    )
    assert bpy.app.version_string == job["version"]
    n = job["chunk"]
    hist = []
    stamps = set()
    halves = np.zeros((2, h, w, 3), dtype=np.float64)
    rows = []
    for i, off in enumerate(range(0, controls["samples"], n)):
        if time.monotonic() + max([20.0] + [2 * t for t in hist]) >= job["end"]:
            break
        verify(job)
        c.use_sample_subset = True
        c.sample_offset = off
        c.sample_subset_length = n
        started = time.monotonic()
        rendered = bpy.ops.render.render(write_still=True)
        assert rendered == {"FINISHED"}
        assert (
            c.device == "GPU"
            and c.use_sample_subset
            and c.sample_offset == off
            and c.sample_subset_length == n
        )
        assert all(getattr(c, k) == v for k, v in controls.items())
        im = bpy.data.images.load(str(dst), check_existing=False)
        pixels = np.empty(h * w * 4, dtype=np.float32)
        im.pixels.foreach_get(pixels)
        bpy.data.images.remove(im)
        dst.unlink()
        rgb = np.ascontiguousarray(pixels.reshape(h, w, 4)[::-1, :, :3])
        assert np.isfinite(rgb).all() and rgb.mean() > 0
        sha = hashlib.sha256(rgb).hexdigest()
        assert sha not in stamps
        stamps.add(sha)
        halves[i % 2] += rgb
        hist.append(time.monotonic() - started)
        rows.append(
            {
                "offset": off,
                "length": n,
                "sha": sha,
                "mean": float(rgb.mean(dtype=np.float64)),
                "seconds": hist[-1],
            }
        )
        print("subset", off, rows[-1]["mean"], hist[-1], flush=True)
    if len(rows) % 2:
        halves[0] -= rgb
        rows.pop()
    if rows:
        halves /= len(rows) // 2
        mean = halves.mean(axis=0)
        assert np.isfinite(mean).all()
        out = target / "strict.npy"
        np.save(out, mean)
        extra = {
            "linear": hashlib.sha256(out.read_bytes()).hexdigest(),
            "mean": float(mean.mean()),
            "split_pct": float(
                100 * np.linalg.norm(halves[0] - halves[1]) / np.linalg.norm(halves[1])
            ),
        }
    else:
        extra = {}
    verify(job)
    print(
        "RESULT "
        + json.dumps(
            dict(
                rows=rows,
                samples=len(rows) * n,
                original=original,
                effective=controls,
                device=names,
                frame=s.frame_current,
                **extra,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main(json.loads(sys.argv[-1]))
