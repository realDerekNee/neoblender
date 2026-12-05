#!/usr/bin/env python3
"""Metal UNet denoiser (HB_DENOISER=metal-nn) vs OIDN on the CPU (HB_DENOISER=oidn) for the same GPU trace:
PSNR of the two final PNGs against each other and of each against the Cycles 1024 spp references (same
PSNR as bench/gpu_bench.py), plus a byte-identity check over repeated runs.

Run:  .venv-bpy/bin/python bench/denoise_quality.py --refs <dir with *_cycles_1024spp.png> [--spp 4,8,24]
          [--hb target/release/neoblender] [--out DIR] [--json results.json] [--repeat 3]
"""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio

ROOT = Path(__file__).resolve().parents[1]
SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def render(hb, scene, out, spp, denoiser):
    env = dict(os.environ, HB_DENOISER=denoiser)
    cmd = [str(hb), "eval", str(ROOT / "examples" / f"{scene}.nb"), "--pathtrace", str(out), "-W", "640", "-H", "480", "-s", str(spp), "--device", "gpu"]
    o = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env).stdout
    t = re.search(r"denoise ([\d.]+)ms via ([\w-]+)", o)
    return float(t[1]), t[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hb", default=str(ROOT / "target" / "release" / "neoblender"))
    ap.add_argument("--refs", required=True)
    ap.add_argument("--spp", default="4,8,24")
    ap.add_argument("--out", default="/tmp/hb_denoise_quality")
    ap.add_argument("--repeat", type=int, default=3, help="runs per config for the byte-identity check")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    identical = True
    for scene in SCENES:
        ref = load(Path(args.refs) / f"{scene}_cycles_1024spp.png")
        for spp in [int(s) for s in args.spp.split(",")]:
            row = {}
            imgs = {}
            for dn in ["oidn", "metal-nn"]:
                p = out / f"{scene}_{spp}spp_{dn}.png"
                hashes = set()
                for _ in range(args.repeat):
                    ms, used = render(args.hb, scene, p, spp, dn)
                    hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
                identical &= len(hashes) == 1
                imgs[dn] = load(p)
                row[dn] = {"used": used, "identical_runs": len(hashes) == 1,
                           "psnr_cycles": round(float(peak_signal_noise_ratio(ref, imgs[dn], data_range=1.0)), 3)}
            row["psnr_nn_vs_oidn"] = round(float(peak_signal_noise_ratio(imgs["oidn"], imgs["metal-nn"], data_range=1.0)), 2)
            row["delta_cycles_db"] = round(row["metal-nn"]["psnr_cycles"] - row["oidn"]["psnr_cycles"], 3)
            res[f"{scene}_{spp}spp"] = row
            print(scene, spp, json.dumps(row), flush=True)
    print("byte-identical across runs:", identical)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
