#!/usr/bin/env python3
"""Round-2 path-tracer benchmark: CLI end-to-end time (fresh process, includes Metal/OIDN start-up and
PNG write) for a baseline binary vs the current one on CPU and GPU, plus PSNR / SSIM of every image
against the Cycles 1024 spp references from bench/quality_compare.py.

Run:  .venv-bpy/bin/python bench/gpu_bench.py --base <old hb> --refs <dir with *_cycles_1024spp.png>
          [--reps 7] [--spp 8,24] [--out DIR] [--json results.json]
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def run(hb, scene, out, spp, device):
    cmd = [str(hb), "eval", str(ROOT / "examples" / f"{scene}.nb"), "--pathtrace", str(out), "-W", "640", "-H", "480", "-s", str(spp)]
    if device:
        cmd += ["--device", device]
    o = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    m = re.search(r"DONE: eval=([\d.]+)ms total=([\d.]+)ms", o)
    t = re.search(r"PATHTRACE .* in ([\d.]+)ms \(trace ([\d.]+)ms(?: on (\w+))?, denoise ([\d.]+)ms", o)
    return {"total_ms": float(m[2]), "eval_ms": float(m[1]), "render_ms": float(t[1]), "trace_ms": float(t[2]), "device": t[3] or "cpu", "denoise_ms": float(t[4])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="baseline hb binary (e.g. round-1 build)")
    ap.add_argument("--hb", default=str(ROOT / "target" / "release" / "neoblender"))
    ap.add_argument("--refs", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--spp", default="8,24")
    ap.add_argument("--out", default="/tmp/hb_gpu_bench")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    configs = [("base", args.base, None), ("cpu", args.hb, "cpu"), ("gpu", args.hb, "gpu")]
    res = {"size": [640, 480], "reps": args.reps, "scenes": {}}
    for scene in SCENES:
        ref = load(Path(args.refs) / f"{scene}_cycles_1024spp.png")
        rs = res["scenes"].setdefault(scene, {})
        for spp in [int(s) for s in args.spp.split(",")]:
            for name, hb, dev in configs:
                img = out / f"{scene}_{name}_{spp}spp.png"
                run(hb, scene, img, spp, dev)  # warm-up (first launch after a build pays OS scanning)
                runs = [run(hb, scene, img, spp, dev) for _ in range(args.reps)]
                med = {k: round(statistics.median(r[k] for r in runs), 1) for k in ("total_ms", "render_ms", "trace_ms", "denoise_ms")}
                im = load(img)
                med["device"] = runs[0]["device"]
                med["psnr_db"] = round(float(peak_signal_noise_ratio(ref, im, data_range=1.0)), 2)
                med["ssim"] = round(float(structural_similarity(ref, im, channel_axis=2, data_range=1.0)), 4)
                rs[f"{name}_{spp}spp"] = med
                print(scene, spp, name, json.dumps(med), flush=True)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
