#!/usr/bin/env python3
"""Fair NeoBlender vs bpy benchmark (same machine, repeated runs, cold vs warm split).

Why this exists: bench/run_bench.py times one fresh `python script.py` per bpy task, so
its "~500 ms" bpy column is mostly `import bpy` (Blender process start-up), and it counts
tokens with a regex rather than a real tokenizer. This script reports, per showcase:

  * tokens with tiktoken o200k_base (hb file with and without its comment lines, and bpy)
  * hb  : median wall time of `neoblender eval x.nb --out x.glb --lint` (fresh process each run)
  * bpy cold : median wall time of `python x_bpy.py` (fresh process each run)
  * bpy import : median wall time of `python -c "import bpy"` (start-up share of the above)
  * bpy warm : median in-process time to run the same script again with bpy already
               imported (what a persistent Blender worker would pay per request)
  * hb pathtrace / Cycles : wall time of the CLI call and the render-only time each reports

Run:  .venv-bpy/bin/python bench/fair_bench.py [--reps N] [--out bench/outputs/fair.json]
"""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "bench"))
from run_bench import BPY_EQUIVALENTS  # noqa: E402

HB = ROOT / "target" / "release" / "neoblender"
PY = ROOT / ".venv-bpy" / "bin" / "python"
EX = ROOT / "examples"

WARM_RUNNER = r'''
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
'''


def wall(cmd, reps, stdin=None):
    ts = []
    last = None
    for _ in range(reps):
        t = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True, input=stdin)
        ts.append((time.perf_counter() - t) * 1000.0)
        if r.returncode != 0:
            raise RuntimeError(f"{cmd} failed: {r.stderr[-800:]}")
        last = r
    return ts, last


def med(xs):
    return round(statistics.median(xs), 2)


def strip_comments(src: str) -> str:
    return "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "bench" / "outputs" / "fair_bench.json"))
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    import tiktoken

    enc = tiktoken.get_encoding("o200k_base")
    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "fair_tmp"
    tmp.mkdir(exist_ok=True)

    machine = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    res = {"machine": machine, "reps": args.reps, "tasks": {}}

    # bpy start-up alone
    imp, _ = wall([str(PY), "-c", "import bpy"], args.reps)
    res["bpy_import_ms"] = med(imp)
    hbv, _ = wall([str(HB), "--version"], args.reps)
    res["hb_spawn_ms"] = med(hbv)

    jobs = {}
    for name, code in BPY_EQUIVALENTS.items():
        jobs[name] = code.replace("__OUT_GLB__", str(tmp / f"{name}_bpy_warm.glb"))
    jobs_path = tmp / "jobs.json"
    jobs_path.write_text(json.dumps(jobs))
    runner = tmp / "warm_runner.py"
    runner.write_text(WARM_RUNNER)
    r = subprocess.run([str(PY), str(runner), str(jobs_path), str(args.reps)], capture_output=True, text=True)
    warm = json.loads(r.stdout.split("WARMJSON", 1)[1])

    for name, code in BPY_EQUIVALENTS.items():
        hb_path = EX / f"{name}.nb"
        src = hb_path.read_text()
        bpy_code = code.replace("__OUT_GLB__", str(tmp / f"{name}_bpy.glb"))
        bpy_file = tmp / f"{name}_bpy.py"
        bpy_file.write_text(bpy_code)

        hb_t, _ = wall([str(HB), "eval", str(hb_path), "--out", str(tmp / f"{name}_hb.glb"), "--lint"], args.reps)
        bpy_t, _ = wall([str(PY), str(bpy_file)], args.reps)
        t = {
            "tokens_o200k": {
                "hb_file": len(enc.encode(src)),
                "hb_no_comments": len(enc.encode(strip_comments(src))),
                "bpy": len(enc.encode(code.strip())),
            },
            "hb_eval_glb_ms": med(hb_t),
            "bpy_cold_ms": med(bpy_t),
            "bpy_warm_ms": med(warm["tasks"][name]),
        }
        tk = t["tokens_o200k"]
        t["token_ratio_bpy_over_hb_no_comments"] = round(tk["bpy"] / tk["hb_no_comments"], 2)
        t["speedup_vs_bpy_cold"] = round(t["bpy_cold_ms"] / t["hb_eval_glb_ms"], 1)
        t["speedup_vs_bpy_warm"] = round(t["bpy_warm_ms"] / t["hb_eval_glb_ms"], 1)
        res["tasks"][name] = t
        print(f"[{name}] tokens hb={tk['hb_no_comments']} (file {tk['hb_file']}) bpy={tk['bpy']} "
              f"| hb={t['hb_eval_glb_ms']}ms bpy cold={t['bpy_cold_ms']}ms warm={t['bpy_warm_ms']}ms "
              f"-> {t['speedup_vs_bpy_cold']}x cold / {t['speedup_vs_bpy_warm']}x warm")

    if not args.skip_render:
        rend = {}
        for name in BPY_EQUIVALENTS:
            hb_path = EX / f"{name}.nb"
            pts, last = wall([str(HB), "eval", str(hb_path), "--pathtrace", str(tmp / f"{name}_pt.png"),
                              "-W", "640", "-H", "480", "-s", "24"], max(3, args.reps // 2))
            m = re.search(r"in ([\d.]+)ms", last.stdout)
            rend[name] = {"hb_pathtrace_24spp_wall_ms": med(pts), "hb_pathtrace_24spp_render_ms": float(m.group(1)) if m else None}
        # Cycles: first call boots the daemon; time warm calls only
        name = "02_studio_product_turntable"
        hb_path = EX / f"{name}.nb"
        cyc_cmd = [str(HB), "eval", str(hb_path), "--cycles", str(tmp / f"{name}_cycles.png"), "-W", "640", "-H", "480", "-s", "32"]
        subprocess.run(cyc_cmd, capture_output=True, text=True)
        cts, last = wall(cyc_cmd, 3)
        m = re.search(r"in ([\d.]+)ms", last.stdout)
        rend[name]["cycles_32spp_wall_ms_warm_daemon"] = med(cts)
        rend[name]["cycles_32spp_render_ms"] = float(m.group(1)) if m else None
        rend[name]["cycles_device"] = (re.search(r"device=(\S+.*?) in", last.stdout) or [None, None])[1]
        res["render"] = rend
        subprocess.run([str(HB), "blender", "shutdown"], capture_output=True)
        print(json.dumps(rend, indent=1))

    print(f"bpy import alone: {res['bpy_import_ms']} ms | hb spawn: {res['hb_spawn_ms']} ms")
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
