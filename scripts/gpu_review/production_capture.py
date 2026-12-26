"""Blender worker for the evaluated production snapshot, keeping the project view."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import bpy

job = json.loads(sys.argv[-1])
if bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False) != {"FINISHED"}:
    raise RuntimeError("failed to load production project")
sc = bpy.context.scene
r = sc.render
if (bpy.app.autoexec_fail or sc.camera is None or r.use_border
        or (r.use_compositing and sc.compositing_node_group is not None)
        or (r.use_sequencer and sc.sequence_editor is not None)):
    raise RuntimeError("requires a complete frame without compositing or sequencing")
r.resolution_x = round(job["height"] * r.resolution_x / r.resolution_y)
r.resolution_y, r.resolution_percentage = job["height"], 100
r.threads_mode, r.threads = "FIXED", 6
r.dither_intensity = 0
v = sc.view_settings
print("PRODUCTION_VIEW", json.dumps(dict(
    scene=sc.name, camera=sc.camera.name, frame=sc.frame_current, res=[r.resolution_x, r.resolution_y],
    view=v.view_transform, look=v.look, exposure=v.exposure, gamma=v.gamma,
    film_transparent=r.film_transparent, compositor=False,
    layers=[[layer.name, layer.use, layer.samples] for layer in sc.view_layers])), flush=True)

# The standalone production config forces AgX and strips the project look.
# Supply the same capture interface using the loaded scene instead.
sys.modules["config"] = SimpleNamespace(job=job, sc=sc, r=r, out=Path(job["out"]))
runpy.run_path(str(Path(__file__).resolve().parents[2] / "bench/production/capture.py"), run_name="__main__")
