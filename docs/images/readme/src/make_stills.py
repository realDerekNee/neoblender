#!/usr/bin/env python3
"""Build the README stills from the benchmark reports (Pillow only).

usage: make_stills.py <round16 dir> <nvidia round5 dir> <out dir> [<reframe-1216 dir>]

- split-<scene>.jpg  left part Cycles 16384 spp, right half NeoBlender 16384 spp (<dir>/eq/ref, nbref): caustics from
  round 16, the robot arm from the 12-16 re-run with its new camera (reframe-1216, when given)
- anim-nvidia.jpg  NVIDIA round 5 turntable animation sheet, NeoBlender 8 spp vs Cycles 32 spp columns
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT = "/System/Library/Fonts/SFNS.ttf"
BG = (14, 15, 17)
INK = (236, 237, 233)
MUTED = (160, 162, 157)
LIME = (190, 242, 100)

def font(size, weight=400):
    f = ImageFont.truetype(FONT, size)
    vals = []
    for a in f.get_variation_axes():
        vals.append({b"Width": 100, b"Optical Size": min(96, max(17, size)), b"GRAD": 400}.get(a["name"], weight))
    f.set_variation_by_axes(vals)
    return f


def save_jpg(im, path, budget=300_000):
    for q in (88, 85, 82, 78, 74, 70):
        im.save(path, "JPEG", quality=q, optimize=True, progressive=True, subsampling="4:2:0")
        if os.path.getsize(path) <= budget:
            break
    print(path, os.path.getsize(path), "bytes, q", q)


def split(r16, out, scene, label_db, frac=0.5, note_right=False):
    a = Image.open(os.path.join(r16, "eq/ref", f"{scene}_cycles_16384spp.png")).convert("RGB")
    b = Image.open(os.path.join(r16, "eq/nbref", f"{scene}_16384spp.png")).convert("RGB")
    w, h = a.size
    im = a.copy()
    sx = int(w * frac)
    im.paste(b.crop((sx, 0, w, h)), (sx, 0))
    im = im.resize((960, 540), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    lx = round(960 * frac)
    d.line((lx, 0, lx, 540), fill=(255, 255, 255), width=2)
    lab = font(17, 600)
    small = font(14, 400)
    for x, txt, right in ((14, "Blender Cycles", False), (946, "NeoBlender", True)):
        tw = d.textlength(txt, font=lab)
        x0 = x - tw - 20 if right else x
        d.rounded_rectangle((x0, 14, x0 + tw + 20, 44), radius=8, fill=(14, 15, 17))
        d.text((x0 + 10, 18), txt, font=lab, fill=INK)
    note = f"16,384 spp each · images agree to {label_db} dB PSNR"
    tw = d.textlength(note, font=small)
    cx = 946 - 10 - tw / 2 if note_right else 480  # right: keep a subject at the bottom centre clear
    d.rounded_rectangle((cx - tw / 2 - 10, 500, cx + tw / 2 + 10, 528), radius=8, fill=(14, 15, 17))
    d.text((cx - tw / 2, 505), note, font=small, fill=MUTED)
    save_jpg(im, os.path.join(out, f"split-{scene}.jpg"))


def anim(nv5, out):
    src = Image.open(os.path.join(nv5, "anim/anim_02_studio_product_turntable_compare.png")).convert("RGB")
    w, h = src.size  # 4 columns x 3 rows
    cw = w // 4
    crop = src.crop((cw * 2, 0, w, h))
    crop = crop.resize((crop.width * 920 // crop.width, crop.height * 920 // crop.width), Image.LANCZOS)
    save_jpg(crop, os.path.join(out, "anim-nvidia.jpg"))


def main():
    r16, nv5, out = sys.argv[1:4]
    reframe = sys.argv[4] if len(sys.argv) > 4 else r16
    os.makedirs(out, exist_ok=True)
    split(r16, out, "q02_caustics", "52.2", 0.33)
    split(reframe, out, "03_robot_arm_ik", "56.4", note_right=True)
    anim(nv5, out)


if __name__ == "__main__":
    main()
