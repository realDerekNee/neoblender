"""Background Blender process for trusted, local first-frame requests only.

Each request replaces the entire Main database. Only Blender and Python
initialization survive. A failure invalidates the process, never its inputs.
"""
import json
import os
from pathlib import Path
import runpy
import sys
import time


def serve():
    import bpy
    here = Path(__file__).resolve().parent
    base = list(sys.path)
    import numpy  # load once, before reporting readiness
    print("NB_HOST_READY", flush=True)
    while line := sys.stdin.readline():
        packet = json.loads(line)
        job = packet["job"]
        assert job["stream_charts"] and job["mip_size"] and not job["edits"]
        script = here / "chart_stream.py" if packet["charts"] else here.parent / "production/capture.py"
        sys.path[:] = base
        for name in ("config", "materials", "chart_stream", "parallel_geometry", "portal"):
            sys.modules.pop(name, None)
        sys.argv[:] = [str(script), "--", json.dumps(job)]
        os.environ["NB_BENCH_LAUNCH_NS"] = str(packet["started"])
        os.environ["NB_FILE_OPEN_NS"] = str(time.time_ns())
        if bpy.ops.wm.open_mainfile(filepath=packet["src"], load_ui=False, use_scripts=False) != {"FINISHED"}:
            raise RuntimeError("failed to open Blender source")
        scope = runpy.run_path(str(script), run_name="__main__")
        if not packet["charts"]:
            bpy.utils.unregister_class(scope["Capture"])
        del scope
        print("NB_HOST_DONE", flush=True)


if __name__ == "__main__":
    serve()
