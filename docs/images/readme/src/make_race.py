#!/usr/bin/env python3
"""Build the README hero GIF: NeoBlender and Cycles on the same clock.

Input is the round-16 equal-quality sweep on the Mac mini (M4 Pro):
`<eq>/results.json` plus the PNG of every (renderer, config, spp) point.
At clock time t each side shows the best image (highest PSNR against its own
16384-spp image) among the renders that finished within t (warm in-process
NeoBlender vs persistent-data Cycles, same machine, 1280x720, cropped here).

usage: make_race.py <eq dir> <out.gif> --fonts DIR [--frames-dir DIR]
Needs Pillow and ffmpeg; fonts: Inter (OFL) and JetBrains Mono (OFL), not shipped in the repo.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw, ImageFont

SCENE = "02_studio_product_turntable"
CROP = (64, 38, 1216, 686)  # 1152x648 of the 1280x720 frame (90%): plinth, vase, ball, capsule (35 mm camera)
PANEL = (720, 405)
STEP_MS = 50
HOLD_FRAMES = 60  # 3 s on the final frame

BG = (14, 15, 17)
INK = (236, 237, 233)
MUTED = (150, 152, 147)
FAINT = (52, 54, 56)
LIME = (190, 242, 100)
CYC = (196, 198, 192)

FONTS = {}


def font(kind, size):
    return ImageFont.truetype(FONTS[kind], size)


def frontier(entries):
    pts = sorted((e["warm_ms"], e["psnr_own"], e["png"], e["spp"]) for e in entries if e.get("psnr_own"))
    out, best = [], -1.0
    for ms, p, png, spp in pts:
        if p > best:
            best = p
            out.append((ms, p, png, spp))
    return out


def at(front, t):
    cur = None
    for pt in front:
        if pt[0] <= t:
            cur = pt
    return cur


def main():
    eq, out_gif = sys.argv[1], sys.argv[2]
    frames_dir = None
    fdir = sys.argv[sys.argv.index("--fonts") + 1]
    FONTS.update({
        "title": os.path.join(fdir, "inter/extras/ttf/InterDisplay-SemiBold.ttf"),
        "label": os.path.join(fdir, "inter/extras/ttf/InterDisplay-Medium.ttf"),
        "small": os.path.join(fdir, "inter/extras/ttf/InterDisplay-Regular.ttf"),
        "mono": os.path.join(fdir, "jbm/fonts/ttf/JetBrainsMono-SemiBold.ttf"),
        "mono_r": os.path.join(fdir, "jbm/fonts/ttf/JetBrainsMono-Medium.ttf"),
    })
    if "--frames-dir" in sys.argv:
        frames_dir = sys.argv[sys.argv.index("--frames-dir") + 1]
    data = json.load(open(os.path.join(eq, "results.json")))[SCENE]
    nb = frontier([e for k, v in data.items() if k.startswith("nb_") for e in v])
    cy = frontier([e for k, v in data.items() if k.startswith("cyc_") for e in v])
    target = next(t for t in data["tiers"] if t["tier"] == 128)
    END_MS = int(target["nb_ms"] // STEP_MS + 2) * STEP_MS  # just past NeoBlender reaching the high tier

    cache = {}

    def tile(png):
        if png not in cache:
            png = os.path.join(eq, os.path.relpath(png, start=png[: png.index("/eq/") + 4]))
            im = Image.open(png).convert("RGB").crop(CROP).resize(PANEL, Image.LANCZOS)
            cache[png] = im
        return cache[png]

    W = PANEL[0] * 2 + 48
    H = 64 + PANEL[1] + 116
    f_title = font("title", 22)
    f_label = font("label", 16)
    f_small = font("small", 14)
    f_clock = font("mono", 30)
    f_db = font("mono_r", 16)

    def frame(t, final=False):
        im = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(im)
        xs = (16, 32 + PANEL[0])
        for x, name in ((xs[0], "NeoBlender"), (xs[1], "Blender Cycles 5.3")):
            d.text((x, 22), name, font=f_title, fill=INK)
            sub = "Metal GPU"
            d.text((x + PANEL[0] - d.textlength(sub, font=f_label), 26), sub, font=f_label, fill=MUTED)
        y0 = 64
        for x, front, accent in ((xs[0], nb, LIME), (xs[1], cy, CYC)):
            pt = at(front, t)
            if pt is None:
                d.rectangle((x, y0, x + PANEL[0] - 1, y0 + PANEL[1] - 1), fill=(24, 25, 28))
                msg = "still rendering the first frame"
                mw = d.textlength(msg, font=f_label)
                d.text((x + (PANEL[0] - mw) / 2, y0 + PANEL[1] / 2 - 9), msg, font=f_label, fill=MUTED)
            else:
                im.paste(tile(pt[2]), (x, y0))
            # quality meter: 34 dB .. 46 dB, the high-tier target marked
            my = y0 + PANEL[1] + 16
            lo, hi = 33.0, 47.0
            d.rounded_rectangle((x, my, x + PANEL[0], my + 6), radius=3, fill=FAINT)
            if pt is not None:
                fx = x + PANEL[0] * max(0.0, min(1.0, (pt[1] - lo) / (hi - lo)))
                d.rounded_rectangle((x, my, fx, my + 6), radius=3, fill=accent)
            tx = x + PANEL[0] * (target["target"] - lo) / (hi - lo)
            d.line((tx, my - 5, tx, my + 11), fill=INK, width=2)
            if pt is None:
                txt = "no image yet"
            else:
                txt = f"{pt[3]} spp   {pt[1]:.1f} dB"
            d.text((x, my + 16), txt, font=f_db, fill=INK)
            if pt is not None and pt[1] >= target["target"]:
                ok = "high quality reached"
                d.text((x + PANEL[0] - d.textlength(ok, font=f_label), my + 15), ok, font=f_label, fill=LIME)
        foot_y = H - 44
        clock = f"{t / 1000:4.2f} s"
        d.text((16, foot_y - 2), clock, font=f_clock, fill=LIME)
        fx = 16 + d.textlength("0.00 s", font=f_clock) + 20
        if final:
            l1 = (f"High quality ({target['target']:.1f} dB): NeoBlender {target['nb_ms'] / 1000:.1f} s, "
                  f"Cycles {target['cyc_ms'] / 1000:.1f} s")
            l2 = "Cycles' time is interpolated between its two nearest measured renders."
            d.text((fx, foot_y), l1, font=f_label, fill=INK)
            d.text((fx, foot_y + 22), l2, font=f_small, fill=MUTED)
        else:
            l1 = "Same Mac mini (M4 Pro), same 1280×720 scene (75% crop). Each side shows its best image"
            l2 = "finished within the elapsed time. dB = PSNR against its own 16,384-spp image."
            d.text((fx, foot_y + 1), l1, font=f_small, fill=MUTED)
            d.text((fx, foot_y + 21), l2, font=f_small, fill=MUTED)
        return im

    tmp = frames_dir or tempfile.mkdtemp(prefix="nb-race-")
    os.makedirs(tmp, exist_ok=True)
    n = 0
    t = 0
    while t <= END_MS:
        frame(t).save(os.path.join(tmp, f"f{n:04d}.png"))
        n += 1
        t += STEP_MS
    last = frame(END_MS, final=True)
    for _ in range(HOLD_FRAMES):
        last.save(os.path.join(tmp, f"f{n:04d}.png"))
        n += 1
    fps = 1000 // STEP_MS
    pal = os.path.join(tmp, "palette.png")
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                    "-vf", "palettegen=max_colors=256:stats_mode=full", pal], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "f%04d.png"),
                    "-i", pal, "-lavfi", "paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle",
                    "-loop", "0", out_gif], check=True)
    frame(1300).save(out_gif.replace(".gif", "-poster.png"))
    if not frames_dir:
        shutil.rmtree(tmp)
    print(out_gif, os.path.getsize(out_gif), "bytes,", n, "frames")


if __name__ == "__main__":
    main()
