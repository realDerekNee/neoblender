"""Blender entry point for one frozen linear reference and its display receipt."""

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def render(manifest, blend, folder, output):
    spec = json.loads(manifest.read_text())
    ref = spec["reference"]
    source = digest(blend)
    if source != spec["source_sha256"] or output.suffix != ".png":
        raise ValueError("unexpected project or display format")
    w, h = spec["width"], spec["height"]
    rgb = np.zeros((h, w, 3), np.float64)
    for seed in ref["seeds"]:
        rgb += np.fromfile(folder / f"{ref['spp']}-{seed}.rgb", "<f4").reshape(h, w, 3)
    rgb /= len(ref["seeds"])
    linear = hashlib.sha256(rgb).hexdigest()
    if linear != ref["linear_mean_sha256"] or not np.isfinite(rgb).all():
        raise ValueError("different linear target")
    if bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False) != {"FINISHED"}:
        raise RuntimeError("could not load display settings")
    scene = bpy.context.scene
    scene.render.dither_intensity = 0
    settings = scene.render.image_settings
    settings.file_format, settings.color_mode, settings.color_depth = "PNG", "RGB", "8"
    target = bpy.data.images.new("Reference", width=w, height=h, alpha=True, float_buffer=True)
    target.alpha_mode = "PREMUL"
    pixels = np.ones((h, w, 4), dtype="f")
    pixels[:, :, :3] = rgb[::-1]
    target.pixels.foreach_set(pixels.ravel())
    target.update()
    target.save_render(str(output), scene=scene)
    receipt = {"source_sha256": source, "linear_mean_sha256": linear, "png_sha256": digest(output)}
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    render(*(Path(arg).resolve() for arg in sys.argv[sys.argv.index("--") + 1 :]))
