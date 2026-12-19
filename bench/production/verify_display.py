"""Validate an existing display transform and split-reference noise in Blender.

Run Blender -b --factory-startup -Y -t 3 -P bench/production/verify_display.py
-- target/production/flat/r6/neo_512r.json [...]. No rendering or tuning.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np


def verify(path):
    job = json.loads(path.read_text())
    assert job["ref"] and job["parts"] > 1 and job["parts"] % 2 == 0
    h, w = job["height"], job["width"]
    neo = path.stem.startswith("neo_") or "_neo_" in path.stem
    sc = bpy.context.scene
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.exposure = job["exposure"]
    sc.view_settings.look = "None"
    sc.view_settings.gamma = 1.0
    sc.view_settings.use_curve_mapping = False
    sc.render.dither_intensity = 0
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.render.image_settings.color_depth = "8"
    im = bpy.data.images.new("Display check", width=w, height=h, float_buffer=True)
    halves = np.zeros((2, h, w, 4), np.float64)
    halves[:, :, :, 3] = 1.0
    for k in range(job["parts"]):
        part = np.fromfile(path.with_suffix(f".{k}.linear"), dtype="<f8")
        rgb = part.reshape(h, w, 3 if neo else 4)[:, :, :3]
        if neo:
            rgb = rgb[::-1]
        halves[k % 2, :, :, :3] += rgb
    halves[:, :, :, :3] *= 2.0 / job["chunks"]
    assert np.isfinite(halves).all()
    for label, values in (("a", halves[0]), ("b", halves[1]), ("blender", halves.mean(axis=0))):
        im.pixels.foreach_set(values.astype(np.float32).ravel())
        im.save_render(str(path.with_suffix(f".{label}.png").resolve()), scene=sc)
    bpy.data.images.remove(im)


for name in sys.argv[sys.argv.index("--") + 1 :]:
    verify(Path(name))
