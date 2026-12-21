#!/usr/bin/env python3
"""README hero from NeoBlender renders of scenes where it beats Cycles, English and Chinese.

usage: make_hero_still.py <results.json> <lane outputs root> <fonts dir> <out dir>

results.json `hero.kind` picks the layout:
  cinematic  one NeoBlender frame full-bleed, the type on a soft dark fall-off
  split      the same frame cut in two: NeoBlender left, Cycles right, each with its time
  trio       three winning production scenes side by side, each with its multiple
Writes hero-{en,zh}.jpg. Frames, times and credits come from results.json, so new results re-make it.
Fonts: Inter Display + Noto Sans SC (OFL), not in the repo.
"""
import io
import os
import subprocess
import sys

from PIL import Image, ImageChops, ImageDraw, ImageFont

from results_lib import load

W, H = 1600, 640
SPLIT_HEIGHT = 704  # Leave space above the head and below the front boot.
INK = (246, 246, 244)
SUB = (205, 208, 204)
ACCENT = (163, 230, 53)
SUBJECT_X = 820

COPY = {
    "en": dict(l1="Cycles quality.", l2a="Up to ", num="{top}×", l2b=" faster.",
               cinematic="This frame: NeoBlender {neo}, Cycles {cyc}. Same Mac, same quality.",
               split="Same frame, same Mac, same image quality.",
               trio="Same Mac, same image quality as Cycles."),
    "zh": dict(l1="Cycles 画质，", l2a="最高快 ", num="{top}", l2b=" 倍。",
               cinematic="这一帧：NeoBlender {neo}，Cycles {cyc}。同一台 Mac，同画质。",
               split="同一帧，同一台 Mac，同画质。",
               trio="同一台 Mac，和 Cycles 同画质。"),
}


class Fonts:
    def __init__(self, fdir, lang):
        self.disp = os.path.join(fdir, "inter/extras/ttf")
        self.cjk = os.path.join(fdir, "NotoSansSC.ttf")
        self.lang = lang

    def latin(self, size, weight="SemiBold"):
        return ImageFont.truetype(os.path.join(self.disp, f"InterDisplay-{weight}.ttf"), size)

    def text(self, size, weight=600):
        if self.lang != "zh":
            return self.latin(size, {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}[weight])
        ft = ImageFont.truetype(self.cjk, size)
        ft.set_variation_by_axes([weight])
        return ft


def secs(v, lang):
    return f"{v:.1f} s" if lang == "en" else f"{v:.1f} 秒"


def cover(img, w, h, fx=0.5, fy=0.5):
    """Scale to cover w x h, then crop around the focus point (fractions of the source)."""
    s = max(w / img.width, h / img.height)
    im = img.resize((round(img.width * s), round(img.height * s)), Image.LANCZOS)
    x = min(max(round(fx * im.width - w / 2), 0), im.width - w)
    y = min(max(round(fy * im.height - h / 2), 0), im.height - h)
    return im.crop((x, y, x + w, y + h))


def falloff(w, h, x0, x1, strength=0.82):
    """Horizontal dark gradient: full strength left of x0, none right of x1 (smoothstep)."""
    g = Image.new("L", (w, 1))
    for x in range(w):
        t = 0.0 if x <= x0 else 1.0 if x >= x1 else (x - x0) / (x1 - x0)
        t = t * t * (3 - 2 * t)
        g.putpixel((x, 0), round(255 * strength * (1 - t)))
    return g.resize((w, h))


def headline(d, F, lang, top, x, y):
    c = COPY[lang]
    head = F.text(64, 600)
    num = F.latin(64, "Bold")
    d.text((x, y), c["l1"], font=head, fill=INK, anchor="ls")
    y += 80
    cx = x
    d.text((cx, y), c["l2a"], font=head, fill=INK, anchor="ls")
    cx += d.textlength(c["l2a"], font=head)
    n = c["num"].format(top=f"{top:.1f}")
    d.text((cx, y), n, font=num, fill=ACCENT, anchor="ls")
    cx += d.textlength(n, font=num)
    d.text((cx, y), c["l2b"], font=head, fill=INK, anchor="ls")
    return y


def credit(d, F, text, x, y, anchor="rs"):
    d.text((x, y), text, font=F.latin(15, "Regular"), fill=(190, 192, 188), anchor=anchor)


def cinematic(res, root, F, lang, hero):
    s = hero["frames"][0]
    src = Image.open(os.path.join(root, s["neo_png"])).convert("RGB")
    fw = round(src.width * H / src.height)
    pic = src.resize((fw, H), Image.LANCZOS)
    # the subjects start at s["subject_x"] of the frame; put that point right of the text column
    ox = SUBJECT_X - round(s.get("subject_x", 0.25) * fw)
    img = Image.new("RGB", (W, H), (6, 8, 10))
    img.paste(pic, (ox, 0))
    black = Image.new("RGB", (W, H), (6, 8, 10))
    img = Image.composite(black, img, falloff(W, H, max(ox, 0) + 40, max(ox, 0) + 360, 1.0))
    d = ImageDraw.Draw(img)
    d.text((72, 176), "NeoBlender", font=F.latin(38, "SemiBold"), fill=INK, anchor="ls")
    y = headline(d, F, lang, hero["top"], 72, 286)
    d.text((72, y + 60), COPY[lang]["cinematic"].format(neo=secs(s["neo_s"], lang), cyc=secs(s["cycles_s"], lang)),
           font=F.text(22, 400), fill=SUB, anchor="ls")
    credit(d, F, s["credit"], 72, H - 28, anchor="ls")
    return img


def split_images(root, hero):
    """Filter each full frame separately, once for both languages. Never alter timed PNGs."""
    s = hero["frames"][0]
    fx, fy = s.get("focus", (0.5, 0.5))
    # Remove bright speckles before patch filtering. Keep a little of the original texture.
    filters = ("format=gbrp,split[original][input];"
               "[input]median=radius=1,nlmeans=s=9:p=5:r=11[clean];"
               "[clean][original]blend=all_expr='A*0.85+B*0.15',format=rgb24")
    frames = []
    for key in ("neo_png", "cycles_png"):
        png = subprocess.check_output([
            "ffmpeg", "-v", "error", "-nostdin", "-i", os.path.join(root, s[key]),
            "-vf", filters, "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-",
        ])
        frames.append(cover(Image.open(io.BytesIO(png)), W, SPLIT_HEIGHT, fx, fy))
    return frames


def split(res, root, F, lang, hero):
    s = hero["frames"][0]
    neo, cyc = hero["images"]
    H = neo.height
    cut = W // 2
    img = neo.copy()
    img.paste(cyc.crop((cut, 0, W, H)), (cut, 0))
    # darken the top band for the type, keep the picture
    band = Image.linear_gradient("L").resize((W, H)).point(lambda v: round(190 * max(0.0, 1 - v / 150)))
    # Keep the headline readable without tinting the face in the middle.
    right = falloff(W, H, 460, 780, 0.72).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    shade = ImageChops.lighter(falloff(W, H, 335, 650, 1.0), right)
    band = Image.composite(band, band.point(lambda v: v // 4), shade)
    img = Image.composite(Image.new("RGB", (W, H), (6, 8, 10)), img, band)
    bottom = Image.linear_gradient("L").resize((W, H)).point(lambda v: round(170 * max(0.0, (v - 175) / 80)))
    img = Image.composite(Image.new("RGB", (W, H), (6, 8, 10)), img, bottom)
    d = ImageDraw.Draw(img)
    d.rectangle((cut - 1, 0, cut + 1, H), fill=(255, 255, 255))
    d.text((56, 70), "NeoBlender", font=F.latin(32, "SemiBold"), fill=INK, anchor="ls")
    c = COPY[lang]
    head, numf = F.text(44, 600), F.latin(44, "Bold")
    d.text((56, 128), c["l1"], font=head, fill=INK, anchor="ls")
    cx = 56
    d.text((cx, 182), c["l2a"], font=head, fill=INK, anchor="ls")
    cx += d.textlength(c["l2a"], font=head)
    n = c["num"].format(top=f"{hero['top']:.1f}")
    d.text((cx, 182), n, font=numf, fill=ACCENT, anchor="ls")
    cx += d.textlength(n, font=numf)
    d.text((cx, 182), c["l2b"], font=head, fill=INK, anchor="ls")
    d.text((56, H - 64), secs(s["neo_s"], lang), font=F.text(56, 700), fill=ACCENT, anchor="ls")
    d.text((56, H - 28), "NeoBlender", font=F.latin(22, "Medium"), fill=SUB, anchor="ls")
    d.text((W - 56, H - 64), secs(s["cycles_s"], lang), font=F.text(56, 700), fill=INK, anchor="rs")
    d.text((W - 56, H - 28), "Blender Cycles", font=F.latin(22, "Medium"), fill=SUB, anchor="rs")
    credit(d, F, s["credit"], W - 24, 34, anchor="rs")
    return img


def trio(res, root, F, lang, hero):
    frames = hero["frames"][:3]
    img = Image.new("RGB", (W, H), (6, 8, 10))
    d = ImageDraw.Draw(img)
    left, gap = 560, 8
    tw = (W - left - gap * 2) // 3
    for i, s in enumerate(frames):
        x = left + i * (tw + gap)
        tile = cover(Image.open(os.path.join(root, s["neo_png"])).convert("RGB"), tw, H, *s.get("focus", (0.5, 0.5)))
        shade = Image.linear_gradient("L").resize((tw, H)).point(lambda v: round(200 * max(0.0, (v - 150) / 105)))
        tile = Image.composite(Image.new("RGB", (tw, H), (6, 8, 10)), tile, shade)
        img.paste(tile, (x, 0))
        d.text((x + 22, H - 70), f"{s['x']:.2f}×", font=F.latin(44, "Bold"), fill=INK, anchor="ls")
        d.text((x + 22, H - 36), s[lang], font=F.text(20, 500), fill=SUB, anchor="ls")
    d.text((64, 196), "NeoBlender", font=F.latin(36, "SemiBold"), fill=INK, anchor="ls")
    head, num = F.text(54, 600), F.latin(54, "Bold")
    c = COPY[lang]
    d.text((64, 296), c["l1"], font=head, fill=INK, anchor="ls")
    cx = 64
    d.text((cx, 366), c["l2a"], font=head, fill=INK, anchor="ls")
    cx += d.textlength(c["l2a"], font=head)
    n = c["num"].format(top=f"{hero['top']:.1f}")
    d.text((cx, 366), n, font=num, fill=ACCENT, anchor="ls")
    cx += d.textlength(n, font=num)
    d.text((cx, 366), c["l2b"], font=head, fill=INK, anchor="ls")
    d.text((64, 420), c["trio"], font=F.text(20, 400), fill=SUB, anchor="ls")
    for i, f in enumerate(frames):
        credit(d, F, f["credit"], 64, H - 92 + i * 24, anchor="ls")
    return img


def main():
    res_path, root, fdir, out = sys.argv[1:5]
    res = load(res_path, quiet=True)
    root = os.path.expanduser(root)
    hero = dict(res["hero"])
    xs = [s["x"] for s in res["suite"]["scenes"] if s["x"] is not None]
    hero["top"] = max(xs)
    by_id = {s["id"]: s for s in res["suite"]["scenes"]}
    for f in hero["frames"]:
        f.update({k: by_id[f["id"]][k] for k in ("x", "neo_s", "cycles_s", "en", "zh") if f["id"] in by_id})
    make = {"cinematic": cinematic, "split": split, "trio": trio}[hero["kind"]]
    if make is split:
        pair = res.get("compare")
        keys = ("id", "neo_png", "cycles_png", "neo_s", "cycles_s")
        if not pair or any(pair[k] != hero["frames"][0].get(k) for k in keys):
            sys.exit("Split hero requires a matching timed comparison on the selected build")
        hero["images"] = split_images(root, hero)
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        img = make(res, root, Fonts(fdir, lang), lang, hero)
        path = os.path.join(out, f"hero-{lang}.jpg")
        img.save(path, quality=94, subsampling=0, optimize=True, progressive=True)
        print(path, os.path.getsize(path), hero["kind"])


if __name__ == "__main__":
    main()
