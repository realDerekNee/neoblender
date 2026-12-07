#!/usr/bin/env python3
"""Build the README stills from the benchmark reports (Pillow only).

usage: make_stills.py <round16 dir> <nvidia round5 dir> <out dir>

- gallery.jpg      six NeoBlender converged renders (round16/eq/nbref, 16384 spp, Metal)
- split-<scene>.jpg  left part Cycles 16384 spp, right half NeoBlender 16384 spp (round16/eq/ref, nbref)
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

SCENES = [
    ("02_studio_product_turntable", "Product turntable"),
    ("q01_glass_transmission", "Glass"),
    ("q02_caustics", "Caustics"),
    ("03_robot_arm_ik", "Robot arm (IK)"),
    ("01_precision_flange", "Precision flange"),
    ("04_architectural_pavilion", "Pavilion"),
]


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


def gallery(r16, out):
    tw, th = 400, 225
    gap = 6
    lab = font(15, 500)
    W = tw * 3 + gap * 2
    H = th * 2 + gap
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    for i, (scene, name) in enumerate(SCENES):
        src = Image.open(os.path.join(r16, "eq/nbref", f"{scene}_16384spp.png")).convert("RGB")
        t = src.resize((tw, th), Image.LANCZOS)
        x, y = (i % 3) * (tw + gap), (i // 3) * (th + gap)
        im.paste(t, (x, y))
        tx = d.textlength(name, font=lab)
        d.rounded_rectangle((x + 8, y + th - 32, x + 8 + tx + 16, y + th - 8), radius=6, fill=(14, 15, 17))
        d.text((x + 16, y + th - 29), name, font=lab, fill=INK)
    save_jpg(im, os.path.join(out, "gallery.jpg"))


def split(r16, out, scene, label_db, frac=0.5):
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
    d.rounded_rectangle((480 - tw / 2 - 10, 500, 480 + tw / 2 + 10, 528), radius=8, fill=(14, 15, 17))
    d.text((480 - tw / 2, 505), note, font=small, fill=MUTED)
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
    os.makedirs(out, exist_ok=True)
    gallery(r16, out)
    split(r16, out, "q02_caustics", "48.4", 0.33)
    split(r16, out, "03_robot_arm_ik", "56.4")
    anim(nv5, out)


if __name__ == "__main__":
    main()
