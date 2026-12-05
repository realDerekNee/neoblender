"""Steady-state path-trace timings of a long-running process (what hb mcp / hb serve pay per render):
build `cargo build --release -p hb-cli --example warm_render`, then `python3 bench/persistent_bench.py out.json` (env SPPS=4,8,24 picks the sample counts).
Gap 0 = back to back, gap 1000 = renders 1 s apart (clocks drop in between)."""

import subprocess, re, statistics, json, sys, os
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
W = str(ROOT / "target" / "release" / "examples" / "warm_render")
EX = str(ROOT / "examples")
scenes = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]
res = {}
for gap in [0, 1000]:
    for spp in [int(x) for x in os.environ.get("SPPS", "4,8,24").split(",")]:
        for s in scenes:
            env = dict(os.environ, PERSIST="1", PAUSE_MS=str(gap), HB_DEBUG="1")
            o = subprocess.run([W, f"{EX}/{s}.hb", str(spp), "12", "gpu"], capture_output=True, text=True, env=env)
            txt = o.stdout + o.stderr
            runs = re.findall(r"total ([\d.]+) ms  trace ([\d.]+) ms on (\w+)  denoise ([\d.]+) ms via ([\w-]+)", txt)
            kern = [float(x) for x in re.findall(r"gpu kernel +([\d.]+) ms", txt)]
            tail = runs[4:]  # after the background OIDN Metal plan is ready
            row = dict(total=statistics.median(float(r[0]) for r in tail), trace=statistics.median(float(r[1]) for r in tail),
                       denoise=statistics.median(float(r[3]) for r in tail), kernel=statistics.median(kern[4:]),
                       denoiser=sorted(set(r[4] for r in tail)), first_total=float(runs[0][0]))
            res[f"gap{gap}_spp{spp}_{s}"] = row
            print(gap, spp, s, json.dumps(row), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
