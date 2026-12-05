"""Usage: .venv-bpy/bin/python bench/spp_default_bench.py out.json <dir with *_cycles_1024spp.png>
Round 3: old default (32 spp) vs new default (12 spp), CLI fresh process, GPU, 640x480, PSNR vs Cycles 1024."""
import subprocess, re, statistics, json, sys
from pathlib import Path
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
ROOT = Path(__file__).resolve().parents[1]
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("out", nargs="?")
_ap.add_argument("refs", nargs="?")
_ap.add_argument("--out", dest="out_flag")
_ap.add_argument("--refs", dest="refs_flag")
_args = _ap.parse_args()
OUT = _args.out_flag or _args.out or _ap.error("--out results.json is required")
REFS = Path(_args.refs_flag or _args.refs or ROOT / "bench" / "outputs" / "quality")
HB = ROOT / "target/release/neoblender"
scenes = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]
load = lambda p: np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0
res = {}
for s in scenes:
    ref = load(REFS / f"{s}_cycles_1024spp.png")
    for spp in (32, 12):
        out = f"/tmp/r3_{s}_{spp}.png"
        cmd = [str(HB), "eval", str(ROOT / "examples" / f"{s}.nb"), "--pathtrace", out, "-W", "640", "-H", "480", "-s", str(spp)]
        subprocess.run(cmd, capture_output=True, check=True)
        ts = []
        for _ in range(7):
            o = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
            ts.append(float(re.search(r"DONE: eval=[\d.]+ms total=([\d.]+)ms", o)[1]))
        res[f"{s}_{spp}"] = {"total_ms": round(statistics.median(ts), 1), "psnr_db": round(float(psnr(ref, load(out), data_range=1.0)), 2)}
        print(s, spp, res[f"{s}_{spp}"], flush=True)
json.dump(res, open(OUT, "w"), indent=1)
