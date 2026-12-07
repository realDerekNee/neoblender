#!/usr/bin/env python3
"""README banner: NeoBlender wordmark + headline over a NeoBlender render, light and dark, English and Chinese.

usage: make_banner.py <hero-dark.png> <hero-light.png> <fonts dir> <out dir>

The hero renders are 1920x768 NeoBlender path traces with the subject in the right ~40% (scene in
docs/images/readme/scenes/). Fonts: Inter Display (OFL) and Noto Sans SC (OFL), not shipped in the repo.
"""
import os
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1600, 640

THEMES = {
    "dark": dict(bg=(19, 21, 24), ink=(241, 243, 240), sub=(168, 172, 166), accent=(190, 242, 100),
                 chip=(38, 41, 46), chip_ink=(206, 210, 204)),
    "light": dict(bg=(244, 243, 239), ink=(22, 24, 27), sub=(88, 92, 96), accent=(77, 124, 15),
                  chip=(228, 227, 221), chip_ink=(52, 56, 60)),
}

COPY = {
    "en": dict(line1="Cycles-quality renders,", line2a="up to ", accent="8×", line2b=" faster.",
               sub="The 3D engine built for AI agents.",
               chips=["Metal", "NVIDIA OptiX", "CPU", "CLI · MCP · HTTP", "runs your bpy"]),
    "zh": dict(line1="Cycles 画质，", line2a="最高快 ", accent="8", line2b=" 倍。",
               sub="给 AI Agent 用的 3D 引擎。",
               chips=["Metal", "NVIDIA OptiX", "CPU", "CLI · MCP · HTTP", "直接跑 bpy"]),
}


def fonts(fdir, lang):
    disp = os.path.join(fdir, "inter/extras/ttf")
    f = {
        "mark": ImageFont.truetype(os.path.join(disp, "InterDisplay-SemiBold.ttf"), 44),
        "head": ImageFont.truetype(os.path.join(disp, "InterDisplay-SemiBold.ttf"), 70),
        "sub": ImageFont.truetype(os.path.join(disp, "InterDisplay-Regular.ttf"), 30),
        "chip": ImageFont.truetype(os.path.join(disp, "InterDisplay-Medium.ttf"), 20),
    }
    if lang == "zh":
        cjk = os.path.join(fdir, "NotoSansSC.ttf")

        def var(size, weight):
            ft = ImageFont.truetype(cjk, size)
            ft.set_variation_by_axes([weight])
            return ft

        f["head"] = var(70, 600)
        f["sub"] = var(30, 400)
        f["chip_cjk"] = var(20, 500)
    return f


def edge_color(hero):
    """Average colour of the render's left edge, so the flat text column continues its backdrop."""
    strip = hero.crop((0, 0, 160, hero.height)).resize((1, 1), Image.BOX)
    return strip.getpixel((0, 0))


def hero_layer(path, theme):
    t = THEMES[theme]
    src = Image.open(path).convert("RGB")
    hero = src.resize((round(src.width * H / src.height), H), Image.LANCZOS)
    t["bg"] = edge_color(hero)
    canvas = Image.new("RGB", (W, H), t["bg"])
    x0 = W - hero.width
    canvas.paste(hero, (x0, 0))
    # fade the render into the flat background towards the text column
    fade_l, fade_r = max(x0, 0) + 0, 900
    mask = Image.new("L", (W, H), 255)
    md = ImageDraw.Draw(mask)
    for x in range(W):
        if x < fade_l:
            v = 0
        elif x < fade_r:
            u = (x - fade_l) / (fade_r - fade_l)
            v = int(255 * (u * u * (3 - 2 * u)))
        else:
            v = 255
        md.line([(x, 0), (x, H)], fill=v)
    flat = Image.new("RGB", (W, H), t["bg"])
    return Image.composite(canvas, flat, mask)


def mark(d, x, y, t, f):
    """Wordmark: a small lime prism glyph + 'NeoBlender'."""
    s = 30
    d.polygon([(x, y + s + 2), (x + s * 0.55, y + 2), (x + s * 1.1, y + s + 2)], fill=t["accent"])
    d.text((x + s * 1.1 + 16, y + s / 2 + 3), "NeoBlender", font=f["mark"], fill=t["ink"], anchor="lm")


def banner(hero, theme, lang, fdir):
    t = THEMES[theme]
    c = COPY[lang]
    f = fonts(fdir, lang)
    im = hero_layer(hero, theme)
    d = ImageDraw.Draw(im)
    x = 96
    mark(d, x, 112, t, f)
    y = 236
    d.text((x, y), c["line1"], font=f["head"], fill=t["ink"])
    y += 86
    d.text((x, y), c["line2a"], font=f["head"], fill=t["ink"])
    x2 = x + d.textlength(c["line2a"], font=f["head"])
    d.text((x2, y), c["accent"], font=f["head"], fill=t["accent"])
    x3 = x2 + d.textlength(c["accent"], font=f["head"])
    d.text((x3, y), c["line2b"], font=f["head"], fill=t["ink"])
    y += 112
    d.text((x, y), c["sub"], font=f["sub"], fill=t["sub"])
    y += 70
    cx = x
    for chip in c["chips"]:
        cf = f.get("chip_cjk", f["chip"]) if any(ord(ch) > 0x2e80 for ch in chip) else f["chip"]
        tw = d.textlength(chip, font=cf)
        d.rounded_rectangle((cx, y, cx + tw + 28, y + 38), radius=19, fill=t["chip"])
        d.text((cx + 14, y + 19), chip, font=cf, fill=t["chip_ink"], anchor="lm")
        cx += tw + 28 + 10
    return im


def save(im, path, budget=300_000):
    for q in (90, 87, 84, 80, 76):
        im.save(path, "JPEG", quality=q, optimize=True, progressive=True)
        if os.path.getsize(path) <= budget:
            break
    print(path, os.path.getsize(path), "q", q)


def main():
    hero_dark, hero_light, fdir, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        sfx = "" if lang == "en" else "-zh"
        save(banner(hero_dark, "dark", lang, fdir), os.path.join(out, f"banner{sfx}-dark.jpg"))
        save(banner(hero_light, "light", lang, fdir), os.path.join(out, f"banner{sfx}-light.jpg"))


if __name__ == "__main__":
    main()
