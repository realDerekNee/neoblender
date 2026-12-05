
import json, sys, time
t0 = time.perf_counter()
import bpy
import_ms = (time.perf_counter() - t0) * 1000.0
jobs = json.load(open(sys.argv[1]))
reps = int(sys.argv[2])
out = {"import_ms_in_runner": import_ms, "tasks": {}}
for name, code in jobs.items():
    times = []
    for r in range(reps + 1):
        t = time.perf_counter()
        exec(compile(code, name, "exec"), {"__name__": "__bench__"})
        dt = (time.perf_counter() - t) * 1000.0
        if r > 0:  # first in-process run warms caches (gltf addon import etc.)
            times.append(dt)
    out["tasks"][name] = times
print("WARMJSON" + json.dumps(out))
