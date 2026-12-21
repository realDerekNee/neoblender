#!/usr/bin/env python3
"""README hero: a NeoBlender film loop with the wordmark and the suite headline, English and Chinese.

usage: make_hero.py <results.json> <film frames dir> <fonts dir> <out dir> [--fps 15] [--seconds 6]

The film is a NeoBlender path-traced 1920x1080 sequence on pure black (frames f0000.png ...); the
text column sits on the black, so no matte is needed. The headline number is the suite's geometric
mean from results.json, so new results re-make the hero. Writes hero-{en,zh}.webp (animated) and
hero-{en,zh}.jpg (first frame, for places that do not animate).

Fonts: Inter Display (OFL) and Noto Sans SC (OFL), not shipped in the repo.
"""
import json
import math
import os
import sys

from PIL import Image, ImageDraw, ImageFont

from results_lib import geomean, load

W, H = 1600, 640
BG = (0, 0, 0)
INK = (244, 245, 242)
SUB = (150, 154, 150)
ACCENT = (163, 230, 53)
SUBJECT_X = 760

VARIANTS = {
    "A": {"en": dict(l1="Cycles quality.", l2a="Up to ", num="{top}×", l2b=" faster.",
                     sub="Spring, a Blender Studio production scene, same Mac."),
          "zh": dict(l1="Cycles 画质，", l2a="最高快 ", num="{top}", l2b=" 倍。",
                     sub="Blender Studio 制作场景 Spring，同一台 Mac。")},
    "B": {"en": dict(l1="Faster than Cycles", l2a="on ", num="{k}", l2b=" known scenes.",
                     sub="Same image quality. New, untuned projects are still catching up."),
          "zh": dict(l1="和 Cycles 同画质，", l2a="", num="{k}", l2b=" 个已知场景更快。",
                     sub="没调过的新工程还在追。")},
    "C": {"en": dict(l1="Path tracing", l2a="", num="", l2b="built for agents.",
                     sub="Matches Cycles on 45 of 45 physics checks."),
          "zh": dict(l1="给 Agent 用的", l2a="", num="", l2b="路径追踪。",
                     sub="45 项物理检查全部对上 Cycles。")},
}

COPY = {
    "en": dict(l1="Cycles quality.", l2a="", num="{g}×", l2b=" faster.",
               sub="Every scene in the suite, one build, same Mac.", fallback="Built for agents.",
               tag="The path tracer built for AI agents"),
    "zh": dict(l1="Cycles 画质，", l2a="快 ", num="{g}", l2b=" 倍。",
               sub="全套场景，同一个版本，同一台 Mac。", fallback="为 Agent 而生。",
               tag="给 AI Agent 用的路径追踪渲染器"),
}


def load_fonts(fdir, lang):
    disp = os.path.join(fdir, "inter/extras/ttf")
    f = {
        "mark": ImageFont.truetype(os.path.join(disp, "InterDisplay-SemiBold.ttf"), 40),
        "head": ImageFont.truetype(os.path.join(disp, "InterDisplay-SemiBold.ttf"), 66),
        "num": ImageFont.truetype(os.path.join(disp, "InterDisplay-Bold.ttf"), 66),
        "sub": ImageFont.truetype(os.path.join(disp, "InterDisplay-Regular.ttf"), 26),
        "tag": ImageFont.truetype(os.path.join(disp, "InterDisplay-Medium.ttf"), 22),
    }
    if lang == "zh":
        cjk = os.path.join(fdir, "NotoSansSC.ttf")

        def var(size, weight):
            ft = ImageFont.truetype(cjk, size)
            ft.set_variation_by_axes([weight])
            return ft

        f["head"] = var(66, 600)
        f["sub"] = var(26, 400)
        f["tag"] = var(22, 500)
    return f


def text_layer(lang, g, fonts, variant=None, facts=None):
    """RGBA overlay with the type; the film shows through everywhere else. Baseline-anchored so the
    Inter numerals and the Noto CJK line share one baseline."""
    c = VARIANTS[variant][lang] if variant else COPY[lang]
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    x = 72
    d.text((x, 190), "NeoBlender", font=fonts["mark"], fill=INK, anchor="ls")
    d.text((x, 300), c["l1"], font=fonts["head"], fill=INK, anchor="ls")
    y, cx = 384, x
    if variant:
        if c["l2a"]:
            d.text((cx, y), c["l2a"], font=fonts["head"], fill=INK, anchor="ls")
            cx += d.textlength(c["l2a"], font=fonts["head"])
        num = c["num"].format(**facts)
        if num:
            nf = fonts["num"] if lang == "en" or num.replace(".", "").isdigit() else fonts["head"]
            d.text((cx, y), num, font=nf, fill=ACCENT, anchor="ls")
            cx += d.textlength(num, font=nf)
        d.text((cx, y), c["l2b"], font=fonts["head"], fill=INK, anchor="ls")
        d.text((x, 462), c["sub"], font=fonts["sub"], fill=SUB, anchor="ls")
        return lay
    if g < 1.0:
        d.text((x, y), c["fallback"], font=fonts["head"], fill=INK, anchor="ls")
        return lay
    if c["l2a"]:
        d.text((cx, y), c["l2a"], font=fonts["head"], fill=INK, anchor="ls")
        cx += d.textlength(c["l2a"], font=fonts["head"])
    num = c["num"].format(g=f"{g:.1f}")
    d.text((cx, y), num, font=fonts["num"], fill=ACCENT, anchor="ls")
    cx += d.textlength(num, font=fonts["num"])
    d.text((cx, y), c["l2b"], font=fonts["head"], fill=INK, anchor="ls")
    d.text((x, 462), c["sub"], font=fonts["sub"], fill=SUB, anchor="ls")
    return lay


def place_frame(frame):
    """Scale the 1920x1080 film frame so the phones fill the right of the banner."""
    scale = H / frame.height
    fw, fh = int(frame.width * scale), H
    fr = frame.resize((fw, fh), Image.LANCZOS)
    canvas = Image.new("RGB", (W, H), BG)
    # across the whole v13 film the leftmost lit pixel is at x 0.0875 of the frame (measured over every
    # 6th frame); the subject never comes further left than SUBJECT_X, clear of the text column
    ox = SUBJECT_X - int(0.0875 * fw)
    canvas.paste(fr, (ox, 0))
    return canvas


def main():
    args = sys.argv[1:]
    fps, seconds = 15, 6.0
    if "--fps" in args:
        i = args.index("--fps"); fps = int(args[i + 1]); del args[i:i + 2]
    if "--seconds" in args:
        i = args.index("--seconds"); seconds = float(args[i + 1]); del args[i:i + 2]
    res_path, frames_dir, fdir, out = args
    res = load(res_path, quiet=True)
    xs = [s["x"] for s in res["suite"]["scenes"] if s["x"] is not None]
    variant = os.environ.get("HERO_VARIANT") or res.get("hero_variant")
    facts = {"top": f"{max(xs):.1f}", "k": sum(1 for x in xs if x > 1.0), "n": len(res["suite"]["scenes"])}
    g = geomean(xs) if xs else 0.0
    if not variant and g < 1.0:
        print(f"WARNING: suite geometric mean {g:.2f}x is below 1: the hero drops its speed line", file=sys.stderr)
    files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
    src_fps = 30
    step = max(1, round(src_fps / fps))
    picks = files[: int(seconds * src_fps)][::step]
    os.makedirs(out, exist_ok=True)
    for lang in ("en", "zh"):
        lay = text_layer(lang, g, load_fonts(fdir, lang), variant, facts)
        frames = []
        for name in picks:
            base = place_frame(Image.open(os.path.join(frames_dir, name)).convert("RGB"))
            base.paste(lay, (0, 0), lay)
            frames.append(base)
        frames[0].save(os.path.join(out, f"hero-{lang}.jpg"), quality=88, optimize=True, progressive=True)
        webp = os.path.join(out, f"hero-{lang}.webp")
        frames[0].save(webp, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                       quality=80, method=4)
        print(webp, os.path.getsize(webp), len(frames), "frames")


if __name__ == "__main__":
    main()
