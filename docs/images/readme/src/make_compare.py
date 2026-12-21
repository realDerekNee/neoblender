#!/usr/bin/env python3
"""README stills from results.json: the split frame against Cycles and the record tiles.

usage: make_compare.py <results.json> <lane outputs root> <fonts dir> <out dir>

compare-{en,zh}.jpg   one frame, left part NeoBlender, right part Cycles (same camera, timed runs)
records-{en,zh}-{light,dark}.jpg   one tile per highlight: the NeoBlender frame, its multiple and times

Image paths in results.json are relative to the lane outputs root (~/Documents/flowith/neoblender-renderer),
which is not in the repo; the JPEGs this writes are. Fonts: Inter Display + Noto Sans SC (OFL).
"""
import json
import os
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

from results_lib import load as load_results

THEME = {
    "dark": dict(bg=(13, 17, 23), card=(21, 27, 35), ink=(240, 246, 252), sub=(145, 152, 161),
                 muted=(125, 133, 144), accent=(101, 163, 13), rule=(38, 44, 54)),
    "light": dict(bg=(255, 255, 255), card=(246, 248, 250), ink=(31, 35, 40), sub=(89, 99, 110),
                  muted=(129, 139, 152), accent=(77, 124, 15), rule=(216, 222, 228)),
}
TXT = {
    "en": dict(neo="NeoBlender", cycles="Blender Cycles", s="s", same="same frame, same Mac",
               arrow="Cycles {c} → {n}", film_whole=" · whole {n}-frame clip",
               film_same="same quality as Cycles", records="Single-scene records"),
    "zh": dict(neo="NeoBlender", cycles="Blender Cycles", s="秒", same="同一帧，同一台 Mac",
               arrow="Cycles {c} → {n}", film_whole=" · 整段 {n} 帧",
               film_same="和 Cycles 同画质", records="单项纪录"),
}


class Fonts:
    def __init__(self, fdir, lang):
        self.disp = os.path.join(fdir, "inter/extras/ttf")
        self.cjk = os.path.join(fdir, "NotoSansSC.ttf")
        self.lang = lang

    def latin(self, size, weight="SemiBold"):
        return ImageFont.truetype(os.path.join(self.disp, f"InterDisplay-{weight}.ttf"), size)

    def text(self, size, weight=500):
        if self.lang != "zh":
            name = {400: "Regular", 500: "Medium", 600: "SemiBold", 700: "Bold"}[weight]
            return self.latin(size, name)
        ft = ImageFont.truetype(self.cjk, size)
        ft.set_variation_by_axes([weight])
        return ft


def secs(v, unit):
    if v < 1:
        return f"{v:.2f} {unit}" if v >= 0.1 else f"{v * 1000:.0f} ms"
    return f"{v:.1f} {unit}" if v < 100 else f"{v:.0f} {unit}"


def load(root, rel):
    return Image.open(os.path.join(root, rel)).convert("RGB")


def split_frame(res, root, fdir, lang, out):
    c = res["compare"]
    T, L, F = THEME["dark"], TXT[lang], Fonts(fdir, lang)
    W, BAR = 1600, 150
    neo = load(root, c["neo_png"])
    IH = round(W * neo.height / neo.width)
    neo = neo.resize((W, IH), Image.LANCZOS)
    cyc = load(root, c["cycles_png"]).resize((W, IH), Image.LANCZOS)
    sx = int(c["split_x"] * W)
    img = Image.new("RGB", (W, IH + BAR), T["bg"])
    img.paste(neo.crop((0, 0, sx, IH)), (0, 0))
    img.paste(cyc.crop((sx, 0, W, IH)), (sx, 0))
    d = ImageDraw.Draw(img)
    d.rectangle((sx - 1, 0, sx + 1, IH), fill=(255, 255, 255))
    # caption bar: left = NeoBlender, right = Cycles, big times
    y = IH + 72
    d.text((48, y), secs(c["neo_s"], TXT["en"]["s"]), font=F.latin(64, "Bold"), fill=(163, 230, 53), anchor="ls")
    d.text((48, y + 44), L["neo"], font=F.latin(26, "Medium"), fill=T["sub"], anchor="ls")
    d.text((W - 48, y), secs(c["cycles_s"], TXT["en"]["s"]), font=F.latin(64, "Bold"), fill=T["ink"], anchor="rs")
    d.text((W - 48, y + 44), L["cycles"], font=F.latin(26, "Medium"), fill=T["sub"], anchor="rs")
    x = c["cycles_s"] / c["neo_s"]
    d.text((W // 2, y), f"{x:.1f}×", font=F.latin(64, "Bold"), fill=T["ink"], anchor="ms")
    d.text((W // 2, y + 44), L["same"], font=F.text(22, 400), fill=T["muted"], anchor="ms")
    path = os.path.join(out, f"compare-{lang}.jpg")
    img.save(path, quality=88, optimize=True, progressive=True)
    print(path, os.path.getsize(path))


def records(res, root, fdir, lang, theme, out):
    items = res["highlights"]["items"]
    T, L, F = THEME[theme], TXT[lang], Fonts(fdir, lang)
    n = len(items)
    gap, pad = 24, 0
    W = 1600
    tw = min((W - gap * (n - 1)) // n, (W - gap * 3) // 4)  # never wider than a four-up tile
    th = tw
    TEXT_H, HEAD = 200, 64
    img = Image.new("RGB", (W, HEAD + th + TEXT_H), T["bg"])
    d = ImageDraw.Draw(img)
    d.text((4, 40), L["records"], font=F.text(30, 600), fill=T["ink"], anchor="ls")
    pad = HEAD
    for i, it in enumerate(items):
        x = i * (tw + gap)
        src = load(root, it["neo_png"])
        x0, y0, x1, y1 = it["crop"]
        crop = src.crop((int(x0 * src.width), int(y0 * src.height), int(x1 * src.width), int(y1 * src.height)))
        # centre-crop to a square tile
        s = min(crop.width, crop.height)
        crop = crop.crop(((crop.width - s) // 2, (crop.height - s) // 2, (crop.width + s) // 2, (crop.height + s) // 2))
        tile = crop.resize((tw, th), Image.LANCZOS)
        mask = Image.new("L", (tw, th), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, tw - 1, th - 1), 18, fill=255)
        img.paste(tile, (x, pad), mask)
        ty = HEAD + th + 78
        d.text((x + 4, ty), f"{it['x']:.2f}×", font=F.latin(64, "Bold"), fill=T["ink"], anchor="ls")
        d.text((x + 4, ty + 42), it[lang], font=F.text(26, 600), fill=T["ink"], anchor="ls")
        if it["cycles_s"] < 2:
            cs, ns = f"{it['cycles_s'] * 1000:,.0f} ms", f"{it['neo_s'] * 1000:,.0f} ms"
        else:
            cs, ns = secs(it["cycles_s"], "s"), secs(it["neo_s"], "s")
        d.text((x + 4, ty + 78), L["arrow"].format(c=cs, n=ns),
               font=F.latin(21, "Regular"), fill=T["sub"], anchor="ls")
        d.text((x + 4, ty + 108), it["resolution"], font=F.latin(19, "Regular"), fill=T["muted"], anchor="ls")
    path = os.path.join(out, f"records-{lang}-{theme}.jpg")
    img.save(path, quality=88, optimize=True, progressive=True)
    print(path, os.path.getsize(path))


def mp4_frames(path, width):
    """Decode every frame of an MP4 with ffmpeg, scaled to `width`."""
    tmp = tempfile.mkdtemp(prefix="nbfilm")
    subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf", f"scale={width}:-1", os.path.join(tmp, "f%04d.png")],
                   check=True)
    return [Image.open(os.path.join(tmp, f)).convert("RGB") for f in sorted(os.listdir(tmp))]


def film_pair(res, root, fdir, lang, out, fps=12):
    v = res["video"]["items"][0]
    T, L, F = THEME["dark"], TXT[lang], Fonts(fdir, lang)
    W, gap, BAR = 1600, 8, 120
    half = (W - gap) // 2
    a = mp4_frames(os.path.join(root, v["neo_mp4"]), half)
    b = mp4_frames(os.path.join(root, v["cycles_mp4"]), half)
    n, fh = min(len(a), len(b)), a[0].height
    frames = []
    for i in range(n):
        img = Image.new("RGB", (W, fh + BAR), T["bg"])
        img.paste(a[i], (0, 0))
        img.paste(b[i], (half + gap, 0))
        d = ImageDraw.Draw(img)
        y = fh + 66
        d.text((40, y), secs(v["neo_s"], "s"), font=F.latin(52, "Bold"), fill=(163, 230, 53), anchor="ls")
        d.text((40, y + 36), L["neo"] + L["film_whole"].format(n=n), font=F.text(22, 500), fill=T["sub"], anchor="ls")
        d.text((half + gap + 40, y), secs(v["cycles_s"], "s"), font=F.latin(52, "Bold"), fill=T["ink"], anchor="ls")
        d.text((half + gap + 40, y + 36), L["cycles"] + L["film_whole"].format(n=n), font=F.text(22, 500),
               fill=T["sub"], anchor="ls")
        d.text((W - 40, y), f"{v['x']:.1f}×", font=F.latin(52, "Bold"), fill=T["ink"], anchor="rs")
        d.text((W - 40, y + 36), L["film_same"], font=F.text(22, 500), fill=T["sub"], anchor="rs")
        frames.append(img)
    path = os.path.join(out, f"film-{lang}.webp")
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0, quality=70, method=6)
    print(path, os.path.getsize(path), n, "frames")


def main():
    res_path, root, fdir, out = sys.argv[1:5]
    res = load_results(res_path, quiet=True)
    root = os.path.expanduser(root)
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        if res["compare"]:
            split_frame(res, root, fdir, lang, out)
        if res["video"]["items"]:
            film_pair(res, root, fdir, lang, out)
        if res["highlights"]["items"]:
            for theme in ("light", "dark"):
                records(res, root, fdir, lang, theme, out)


if __name__ == "__main__":
    main()
