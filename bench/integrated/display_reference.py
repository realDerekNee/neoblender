"""Generate display references from the paired linear targets in Blender, outside timing."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def convert(job):
    import bpy

    if bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False) != {"FINISHED"}:
        raise ValueError("project load failed")
    scene = bpy.context.scene
    control = job["controls"]
    view = scene.view_settings
    if (bpy.app.autoexec_fail or bpy.app.build_hash.decode() != job["version"]
            or scene.name != control["scene"] or scene.frame_current != control["frame"]
            or not scene.camera or scene.camera.name != control["camera"]
            or [view.view_transform, view.look, view.exposure, view.gamma] !=
            [control[k] for k in ("view", "look", "exposure", "gamma")]):
        raise ValueError("different reference view settings or Blender")
    render = scene.render
    w, h = control["res"]
    render.resolution_x, render.resolution_y, render.resolution_percentage = w, h, 100
    render.dither_intensity = 0
    render.image_settings.file_format = "PNG"
    render.image_settings.color_mode = "RGB"
    render.image_settings.color_depth = "8"
    image = bpy.data.images.new("Linear display target", width=w, height=h, alpha=True, float_buffer=True)
    image.alpha_mode = "PREMUL"
    pixels = np.ones((h, w, 4), np.float32)
    sources = []
    for path, expected in job["sources"]:
        data = np.fromfile(path, dtype="<f4").reshape(h, w, 3)
        if hashlib.sha256(data).hexdigest() != expected or not np.isfinite(data).all():
            raise ValueError("changed linear reference")
        sources.append(data.astype(np.float64))
    a, b = sources
    if np.array_equal(a, b):
        raise ValueError("identical reference frames")
    target = (a + b) * 0.5

    def save(frame, dest):
        pixels[:, :, :3] = frame[::-1]
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.save_render(str(dest), scene=scene)

    dest = Path(job["out"])
    if job.get("check"):
        save(a, dest.with_suffix(".check.png"))
    save(target, dest)
    return dict(linear_sha256=hashlib.sha256(target).hexdigest(),
                png_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(), view=view.view_transform)


if __name__ == "__main__":
    for spec in json.loads(sys.argv[-1]):
        print("DISPLAY", json.dumps(convert(spec)), flush=True)
