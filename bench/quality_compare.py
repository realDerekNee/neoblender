#!/usr/bin/env python3
"""Render-quality comparison: NeoBlender path tracer vs Blender 5.3 Cycles, same scene, same camera.

For every showcase scene this renders (640x480 by default):
  * Cycles reference  : --ref-spp samples (default 1024), OIDN on   -> "ground truth" look
  * Cycles budget     : --cyc-spp samples (default 32), OIDN on     -> what run_bench.py renders
  * NeoBlender        : --hb-spp samples (default 24), A-Trous on   -> what run_bench.py renders
  * NeoBlender high   : --hb-high-spp samples (default 512), denoise off -> NeoBlender's converged look
and writes a labelled side-by-side PNG plus metrics (PSNR / SSIM against the Cycles reference, on the
8-bit sRGB images each tool hands an agent). Metrics measure *agreement with Cycles*, so differences in
materials or tone mapping count as error, which is the point: the .blend export promises the same scene.

Run:  .venv-bpy/bin/python bench/quality_compare.py --out DIR [--scenes a,b] [--ref-spp N]
"""

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT = Path(__file__).resolve().parent.parent
HB = ROOT / "target" / "release" / "neoblender"
EX = ROOT / "examples"
SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]
FONT_PATHS = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc",
              "/System/Library/Fonts/Helvetica.ttc"]


def font(size):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def run(cmd):
    cmd = [str(c) for c in cmd]
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = (time.perf_counter() - t) * 1000.0
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(map(str, cmd))}\n{r.stderr[-1500:]}")
    m = re.search(r"in ([\d.]+)ms", r.stdout)
    return wall, (float(m.group(1)) if m else None), r.stdout


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def metrics(img, ref):
    return {
        "psnr_db": round(float(peak_signal_noise_ratio(ref, img, data_range=1.0)), 2),
        "ssim": round(float(structural_similarity(ref, img, channel_axis=2, data_range=1.0)), 4),
    }


def label_tile(path, title, sub, w, h):
    im = Image.open(path).convert("RGB").resize((w, h))
    bar = 64
    tile = Image.new("RGB", (w, h + bar), (18, 18, 22))
    tile.paste(im, (0, bar))
    d = ImageDraw.Draw(tile)
    d.text((12, 6), title, fill=(240, 240, 245), font=font(24))
    d.text((12, 36), sub, fill=(170, 175, 185), font=font(18))
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("-W", type=int, default=640)
    ap.add_argument("-H", type=int, default=480)
    ap.add_argument("--ref-spp", type=int, default=1024)
    ap.add_argument("--cyc-spp", type=int, default=32)
    ap.add_argument("--hb-spp", type=int, default=24)
    ap.add_argument("--hb-high-spp", type=int, default=512)
    ap.add_argument("--reuse-ref", action="store_true", help="keep existing Cycles reference PNGs")
    ap.add_argument("--tag", default="", help="label prefix, e.g. 'v0.1.0' or 'round1'")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    W, H = args.W, args.H
    report = {"size": [W, H], "ref_spp": args.ref_spp, "scenes": {}}

    for name in args.scenes.split(","):
        hb_file = EX / f"{name}.nb"
        p_ref = out / f"{name}_cycles_{args.ref_spp}spp.png"
        p_cyc = out / f"{name}_cycles_{args.cyc_spp}spp.png"
        p_hb = out / f"{name}_hb_{args.hb_spp}spp.png"
        p_hbh = out / f"{name}_hb_{args.hb_high_spp}spp_raw.png"
        rec = {}
        if not (args.reuse_ref and p_ref.exists()):
            # warm the daemon + kernels so the timed call is a warm render
            run([HB, "eval", hb_file, "--cycles", out / "_warm.png", "-W", "64", "-H", "48", "-s", "1"])
            w, r, _ = run([HB, "eval", hb_file, "--cycles", p_ref, "-W", W, "-H", H, "-s", args.ref_spp])
            rec["cycles_ref"] = {"wall_ms": round(w, 1), "render_ms": r}
        w, r, _ = run([HB, "eval", hb_file, "--cycles", p_cyc, "-W", W, "-H", H, "-s", args.cyc_spp])
        rec["cycles_budget"] = {"spp": args.cyc_spp, "wall_ms": round(w, 1), "render_ms": r}
        w, r, _ = run([HB, "eval", hb_file, "--pathtrace", p_hb, "-W", W, "-H", H, "-s", args.hb_spp])
        rec["hb"] = {"spp": args.hb_spp, "wall_ms": round(w, 1), "render_ms": r}
        w, r, _ = run([HB, "eval", hb_file, "--pathtrace", p_hbh, "-W", W, "-H", H, "-s", args.hb_high_spp, "--no-denoise"])
        rec["hb_high"] = {"spp": args.hb_high_spp, "wall_ms": round(w, 1), "render_ms": r}

        ref = load(p_ref)
        for key, p in [("cycles_budget", p_cyc), ("hb", p_hb), ("hb_high", p_hbh)]:
            rec[key].update(metrics(load(p), ref))
        report["scenes"][name] = rec

        tw, th = 480, 360
        tiles = [
            label_tile(p_hb, f"{args.tag} NeoBlender {args.hb_spp}spp+Denoise",
                       f"{rec['hb']['render_ms']:.0f} ms · PSNR {rec['hb']['psnr_db']} · SSIM {rec['hb']['ssim']}", tw, th),
            label_tile(p_hbh, f"{args.tag} NeoBlender {args.hb_high_spp}spp Raw",
                       f"{rec['hb_high']['render_ms']:.0f} ms · PSNR {rec['hb_high']['psnr_db']} · SSIM {rec['hb_high']['ssim']}", tw, th),
            label_tile(p_cyc, f"Cycles {args.cyc_spp}spp+OIDN (Metal GPU)",
                       f"{rec['cycles_budget']['render_ms']:.0f} ms · PSNR {rec['cycles_budget']['psnr_db']} · SSIM {rec['cycles_budget']['ssim']}", tw, th),
            label_tile(p_ref, f"Cycles {args.ref_spp}spp Reference",
                       "PSNR/SSIM reference baseline", tw, th),
        ]
        sheet = Image.new("RGB", (tw * 2 + 6, (th + 64) * 2 + 6), (8, 8, 10))
        for i, t in enumerate(tiles):
            sheet.paste(t, ((i % 2) * (tw + 6), (i // 2) * (th + 64 + 6)))
        sheet.save(out / f"{name}_compare.png")
        print(f"[{name}] hb {rec['hb']} | hb_high {rec['hb_high']} | cycles {rec['cycles_budget']}")

    subprocess.run([HB, "blender", "shutdown"], capture_output=True)
    (out / "quality.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print("saved", out / "quality.json")


if __name__ == "__main__":
    main()
