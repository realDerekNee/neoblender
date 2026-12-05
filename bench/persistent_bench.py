"""Steady-state path-trace timings of a long-running process (what neoblender mcp / neoblender serve pay per render):
build `cargo build --release -p neoblender-cli --example warm_render`, then `python3 bench/persistent_bench.py --out out.json`.
Gap 0 = back to back, gap 1000 = renders 1 s apart (clocks drop in between).
WARM_RENDER=<path> benchmarks another build (e.g. a baseline); the environment is passed through, so
HB_DENOISER=oidn|metal-nn|atrous or DENOISE=0 select the denoiser. SPP=4,8,24 (or SPPS) and GAPS=0,1000 override the sweep."""

import subprocess, re, statistics, json, sys, os
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
W = os.environ.get("WARM_RENDER", str(ROOT / "target" / "release" / "examples" / "warm_render"))
EX = str(ROOT / "examples")
# Output path: `--out file.json` or a bare positional `file.json`. (Round 4 passed `--out` to the old
# positional-only parser, which wrote the results to a file literally named `--out` in the repo root.)
_a = [a for a in sys.argv[1:]]
if "--out" in _a:
    OUT = _a[_a.index("--out") + 1]
elif _a and not _a[0].startswith("-"):
    OUT = _a[0]
else:
    sys.exit("usage: persistent_bench.py --out results.json")
scenes = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]
res = {}
for gap in [int(g) for g in os.environ.get("GAPS", "0,1000").split(",")]:
    for spp in [int(s) for s in os.environ.get("SPP", os.environ.get("SPPS", "4,8,24")).split(",")]:
        for s in scenes:
            env = dict(os.environ, PERSIST="1", PAUSE_MS=str(gap), HB_DEBUG="1")
            o = subprocess.run([W, f"{EX}/{s}.nb", str(spp), "12", "gpu"], capture_output=True, text=True, env=env)
            txt = o.stdout + o.stderr
            runs = re.findall(r"total ([\d.]+) ms  trace ([\d.]+) ms on (\w+)  denoise ([\d.]+) ms via ([\w-]+)", txt)
            kern = [float(x) for x in re.findall(r"gpu kernel +([\d.]+) ms", txt)]
            nn = [float(x) for x in re.findall(r"metal-nn gpu +([\d.]+) ms", txt)]
            tail = runs[4:]  # after the background OIDN Metal plan is ready
            row = dict(total=statistics.median(float(r[0]) for r in tail), trace=statistics.median(float(r[1]) for r in tail),
                       denoise=statistics.median(float(r[3]) for r in tail), kernel=statistics.median(kern[4:]),
                       nn_gpu=statistics.median(nn[4:]) if len(nn) > 4 else None,
                       denoiser=sorted(set(r[4] for r in tail)), first_total=float(runs[0][0]))
            res[f"gap{gap}_spp{spp}_{s}"] = row
            print(gap, spp, s, json.dumps(row), flush=True)
json.dump(res, open(OUT, "w"), indent=1)
