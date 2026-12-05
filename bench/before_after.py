#!/usr/bin/env python3
"""Before/after render-quality sheet: an earlier NeoBlender render vs the current one vs the Cycles reference.

Both NeoBlender images are scored against the *same* Cycles reference (PSNR / SSIM on the 8-bit sRGB
images), so the numbers are directly comparable even though the reference itself was re-rendered from the
corrected .blend export.

Run:
  .venv-bpy/bin/python bench/before_after.py --before DIR --before-tag v0.1.0 \
      --after DIR --after-tag round1 --ref DIR --out DIR [--spp 24]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

SCENES = ["01_precision_flange", "02_studio_product_turntable", "03_robot_arm_ik", "04_architectural_pavilion"]
FONTS = ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/Helvetica.ttc"]


def font(size):
    for p in FONTS:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


def load(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64) / 255.0


def score(img, ref):
    return {
        "psnr_db": round(float(peak_signal_noise_ratio(ref, img, data_range=1.0)), 2),
        "ssim": round(float(structural_similarity(ref, img, channel_axis=2, data_range=1.0)), 4),
    }


def tile(path, title, sub, w, h):
    im = Image.open(path).convert("RGB").resize((w, h))
    bar = 64
    t = Image.new("RGB", (w, h + bar), (18, 18, 22))
    t.paste(im, (0, bar))
    d = ImageDraw.Draw(t)
    d.text((12, 6), title, fill=(240, 240, 245), font=font(24))
    d.text((12, 36), sub, fill=(170, 175, 185), font=font(18))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--before-tag", default="v0.1.0")
    ap.add_argument("--after", required=True)
    ap.add_argument("--after-tag", default="round1")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-spp", type=int, default=1024)
    ap.add_argument("--spp", type=int, default=24)
    ap.add_argument("--before-spp", type=int, default=None, help="default: --spp")
    ap.add_argument("--after-spp", type=int, default=None, help="default: --spp")
    ap.add_argument("--before-note", default="", help="extra text on the before tile, e.g. timing")
    ap.add_argument("--after-note", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenes", default=",".join(SCENES))
    a = ap.parse_args()

    bspp, aspp = a.before_spp or a.spp, a.after_spp or a.spp
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {}
    tw, th = 480, 360
    for s in a.scenes.split(","):
        pb = Path(a.before) / f"{s}_hb_{bspp}spp.png"
        pa = Path(a.after) / f"{s}_hb_{aspp}spp.png"
        pr = Path(a.ref) / f"{s}_cycles_{a.ref_spp}spp.png"
        ref = load(pr)
        mb, ma = score(load(pb), ref), score(load(pa), ref)
        rep[s] = {a.before_tag: mb, a.after_tag: ma}
        tiles = [
            tile(pb, f"{a.before_tag} NeoBlender {bspp}spp", f"{a.before_note.replace('{scene}', s[:2])}PSNR {mb['psnr_db']} dB · SSIM {mb['ssim']}", tw, th),
            tile(pa, f"{a.after_tag} NeoBlender {aspp}spp", f"{a.after_note.replace('{scene}', s[:2])}PSNR {ma['psnr_db']} dB · SSIM {ma['ssim']}", tw, th),
            tile(pr, f"Cycles {a.ref_spp}spp Reference", "Same .blend export · Metric baseline", tw, th),
        ]
        sheet = Image.new("RGB", (tw * 3 + 12, th + 64), (8, 8, 10))
        for i, t in enumerate(tiles):
            sheet.paste(t, (i * (tw + 6), 0))
        sheet.save(out / f"{s}_before_after.png")
        print(s, rep[s])
    (out / "before_after.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
