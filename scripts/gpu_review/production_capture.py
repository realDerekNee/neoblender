"""Blender worker for the evaluated production snapshot, keeping the project view."""
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

BENCH = Path(__file__).resolve().parents[2] / "bench"
sys.path.insert(0, str(BENCH / "integrated"))
from cycles_policy import full_region
from release_policy import compositor_active


def validate_project(sc, autoexec_fail):
    r = sc.render
    if autoexec_fail:
        raise RuntimeError("original rig or script disabled")
    if sc.camera is None:
        raise RuntimeError("missing project camera")
    # The paired Cycles worker accepts an exact full-frame rectangle.
    # Never clear a border, enable scripts or detach any compositor.
    if not full_region(r) or (r.use_border and r.use_crop_to_border):
        raise RuntimeError("active render border or crop")
    if compositor_active(sc):
        raise RuntimeError("active compositor")
    if r.use_sequencer and sc.sequence_editor is not None and len(sc.sequence_editor.strips):
        raise RuntimeError("active sequencer with strips")


def main():
    import bpy

    job = json.loads(sys.argv[-1])
    if bpy.ops.wm.open_mainfile(filepath=job["blend"], load_ui=False, use_scripts=False) != {"FINISHED"}:
        raise RuntimeError("failed to load production project")
    sc = bpy.context.scene
    r = sc.render
    validate_project(sc, bpy.app.autoexec_fail)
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
    runpy.run_path(str(BENCH / "production/capture.py"), run_name="__main__")


if __name__ == "__main__":
    main()
