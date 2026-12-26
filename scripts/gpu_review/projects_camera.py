"""Read the saved camera before configuring the disposable Blender project worker."""
import json
from pathlib import Path
import runpy
import sys

import bpy


@bpy.app.handlers.persistent
def review_camera(*_):
    scene = bpy.context.scene
    camera = scene.camera
    lens = camera.data
    dof = lens.dof
    print("REVIEW_CAMERA", json.dumps(dict(
        camera=camera.name, frame=scene.frame_current, projection=lens.type,
        matrix_world=[list(row) for row in camera.matrix_world],
        lens=lens.lens, sensor=[lens.sensor_width, lens.sensor_height, lens.sensor_fit],
        shift=[lens.shift_x, lens.shift_y], clip=[lens.clip_start, lens.clip_end],
        ortho_scale=lens.ortho_scale, pixel_aspect=[scene.render.pixel_aspect_x, scene.render.pixel_aspect_y],
        dof=dof.use_dof, focus=dof.focus_distance, target=dof.focus_object.name if dof.focus_object else None,
        fstop=dof.aperture_fstop, blades=dof.aperture_blades, ratio=dof.aperture_ratio,
        rotation=dof.aperture_rotation,
    ), allow_nan=False), flush=True)


bpy.app.handlers.load_post.append(review_camera)
if "view_layer" in json.loads(sys.argv[-1]):
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "bench/integrated/compat/instance_entry.py"))
