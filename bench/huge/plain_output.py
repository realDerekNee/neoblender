"""Timed transfer to Blender for a project whose compositor is inactive."""

import hashlib
import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "integrated"))
from film_planes import unpack
from live_film import LiveFilm
from release_policy import compositor_active


def main(job):
    start = time.perf_counter()
    if bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False) != {"FINISHED"}:
        raise ValueError("project load failed")
    sc = bpy.context.scene
    r = sc.render
    w, h = job["width"], job["height"]
    if bpy.app.autoexec_fail or w != round(h * r.resolution_x / r.resolution_y) or compositor_active(sc):
        raise ValueError("requires an unmodified aspect ratio and an inactive compositor")
    if r.use_sequencer and sc.sequence_editor and len(sc.sequence_editor.strips):
        raise ValueError("project includes an output sequence")
    r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100
    r.dither_intensity = 0
    image = bpy.data.images.new("Integrated Combined", width=w, height=h, alpha=True, float_buffer=True)
    image.alpha_mode = "PREMUL"
    rows = []
    live = LiveFilm(dict(job, requested_passes={0}))
    prep = (time.perf_counter() - start) * 1000
    try:
        for i in range(job["count"]):
            begin = time.perf_counter()
            handle = live.frame(i)
            received = time.perf_counter()
            with handle as film:
                pixels = unpack(film, w, h, job["spp"], {0})[0]
            live.combined({0: pixels})
            normalized = time.perf_counter()
            image.pixels.foreach_set(pixels.ravel())
            image.update()
            done = time.perf_counter()
            dest = Path(job["out"]) / str(i)
            r.image_settings.file_format = "PNG"
            r.image_settings.color_mode = "RGB"
            r.image_settings.color_depth = "8"
            image.save_render(str(dest.with_suffix(".png")), scene=sc)
            image.pixels.foreach_get(pixels.ravel())
            rgb = pixels[::-1, :, :3].copy()
            if not np.isfinite(rgb).all() or rgb.max() <= 0:
                raise ValueError("invalid Combined")
            rgb.tofile(dest.with_suffix(".rgb"))
            phases = dict(trace_handoff=(received-begin)*1000, normalize=(normalized-received)*1000,
                          blender=(done-normalized)*1000)
            rows.append(dict(ms=(done-begin)*1000, phases_ms=phases, sha=hashlib.sha256(rgb).hexdigest()))
        trace = live.finish()
    finally:
        live.close()
    device = [r.compositor_device, r.compositor_precision]
    return dict(rows=rows, trace=trace, compositor=False, configured=device, project_device=device,
                prep_ms=prep, passes=[0], view=sc.view_settings.view_transform, look=sc.view_settings.look,
                exposure=sc.view_settings.exposure, gamma=sc.view_settings.gamma,
                camera=sc.camera.name, frame=sc.frame_current, version=bpy.app.build_hash.decode())


if __name__ == "__main__":
    print("RESULT", json.dumps(main(json.loads(sys.argv[-1]))), flush=True)
