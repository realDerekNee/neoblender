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
    number = 0
    staged = None
    while line := sys.stdin.readline():
        packet = json.loads(line)
        if staged is None:
            opening = time.time_ns()
            if bpy.ops.wm.open_mainfile(filepath=packet["src"], load_ui=False, use_scripts=False) != {"FINISHED"}:
                raise RuntimeError("failed to open Blender source")
            opened = time.time_ns()
            if packet.get("open_only"):
                if number:
                    raise ValueError("first-request barrier requires an unused host")
                staged = packet["src"]
                print("NB_ARMED", flush=True)
                continue
        elif staged != packet["src"] or not packet["job"].get("barrier"):
            raise ValueError("unexpected render following file load")
        elif not opened <= packet["started"]:
            raise ValueError("render requested before file was opened")
        job = packet["job"]
        number += 1
        cycles = job.get("engine") == "cycles"
        assert not job["edits"] and (cycles or (job["stream_charts"] and job["mip_size"]))
        script = here / "chart_stream.py" if packet["charts"] else here.parent / "production/capture.py"
        if cycles:
            assert not packet["charts"] and number == 1
            script = here.parent / "production/cycles.py"
        sys.path[:] = base
        for name in ("config", "materials", "chart_stream", "parallel_geometry", "portal"):
            sys.modules.pop(name, None)
        sys.argv[:] = [str(script), "--", json.dumps(job)]
        os.environ["NB_BENCH_LAUNCH_NS"] = str(packet["started"])
        os.environ["NB_FILE_OPEN_NS"] = str(packet["started"] if staged else opening)
        print("NB_OPEN " + json.dumps(dict(sequence=number, pid=os.getpid(), start=packet["started"],
                                          opening=opening, opened=opened, staged=bool(staged))), flush=True)
        staged = None
        scope = runpy.run_path(str(script), run_name="__main__")
        if not packet["charts"] and not cycles:
            bpy.utils.unregister_class(scope["Capture"])
        del scope
        print("NB_HOST_DONE", flush=True)


if __name__ == "__main__":
    serve()
