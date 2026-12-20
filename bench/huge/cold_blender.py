"""Run capture, then composite unless a concurrent Blender host owns the film."""

import json
import runpy
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
job = json.loads(sys.argv[-1])
state = runpy.run_path(str(folder / "instanced.py"))
if not state["complete"] or not state["project_post"]:
    raise RuntimeError("capture or original compositor missing")
out = Path(job["out"])
if not job.get("early"):
    (out / "ready").touch(exist_ok=False)
if not job.get("parallel_post"):
    scene = state["sc"]
    scene.render.use_compositing = True
    view = scene.view_settings
    view.view_transform, view.look, view.gamma, view.use_curve_mapping = state[
        "project_view"
    ]
    job.update(
        source=job["out"],
        width=scene.render.resolution_x,
        compositor=job.get("compositor", "project"),
    )
    sys.argv[-1] = json.dumps(job)
    runpy.run_path(
        str(folder / "composite.py"), init_globals={"capture_start": state["start"]}
    )
