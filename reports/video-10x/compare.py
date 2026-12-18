"""Assemble a synchronized review reel from measured outputs, with no frame interpolation."""
from pathlib import Path
import csv
import sys
import subprocess as sp

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench import N, SCRATCH, decode, mp4, truth

OUT = Path(__file__).parent
FONTS = Path("/System/Library/Fonts")
SANS = str(FONTS/"Hiragino Sans GB.ttc")
MONO = str(FONTS/"Menlo.ttc")
WHITE, TEAL, GOLD, GREY = "#f2f5f9", "#66e7ce", "#f3c889", "#a2afbc"
BG = "#11171e"


def label(draw, xy, value, size, color=WHITE, *, mono=False, right=False, bold=False):
    font = ImageFont.truetype(MONO if mono else SANS, size, index=int(bold))
    draw.text(xy, value, fill=color, font=font, anchor="rm" if right else "lm")


def measure_rows(scene, key):
    with (SCRATCH / f"{scene}-{key}.csv").open() as f:
        return list(csv.DictReader(f))


def make(scene, old, new):
    a, b, ref = decode(mp4(scene, old)), decode(mp4(scene, new)), truth(scene)
    metrics = [measure_rows(scene, k) for k in (old, new)]
    worst = int(np.argmin([float(r["psnr_db"]) for r in metrics[1]]))
    title, technique = {
        "interior": ("01    日光客厅    /    滑轨平移", "多视点深度重投影"),
        "perfume": ("02    玻璃香水瓶    /    固定光心摇摄", "方向图重投影"),
    }[scene]
    k, spp, scale = new[1:].split("-")
    old_desc = ("原生时域" if old.startswith("d") else "独立逐帧") + f"    /    {old[1:]} spp"
    template = Image.new("RGB", (1600, 900), BG)
    g = ImageDraw.Draw(template)
    label(g, (24, 39), "NEOBLENDER", 26, mono=True, bold=True)
    label(g, (245, 39), title, 26, bold=True)
    label(g, (1300, 39), "768 × 432     /     24 fps", 18, GREY, mono=True, right=True)
    g.line((24, 75, 1575, 75), "#36404a", 2)
    for x, desc, color in [(24, old_desc, GOLD), (808, f"{technique}    /    {k} 视点 × {spp} spp", TEAL)]:
        g.rectangle([x, 100, x+5, 123], fill=color)
        label(g, (x+18, 112), desc, 22, color, bold=True)
    for x, desc, color in [(24, "基线", GOLD), (552, "新方法", TEAL), (1080, "独立参考    /    256 spp", WHITE)]:
        label(g, (x, 613), desc, 20, color, bold=True)
        label(g, (x+496, 613), "2×", 19, GREY, right=True, mono=True)
    g.rectangle((24, 869, 1575, 872), "#36404a")
    video = OUT / f"{scene}-comparison.mp4"
    pipe = sp.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-s", "1600x900",
                     "-pixel_format", "rgb24", "-framerate", "24", "-i", "-", "-an", "-c:v", "libx264",
                     "-crf", "12", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", video],
                    stdin=sp.PIPE)
    # Exact source pixels in the upper views. Crops share the same coordinates and use pixel replication.
    for i in range(N):
        panel = template.copy()
        draw = ImageDraw.Draw(panel)
        label(draw, (1576, 39), f"FRAME  {i:03d} / {N-1}", 20, WHITE, right=True, mono=True)
        for x, seq in zip((792, 1576), metrics):
            row = seq[i]
            value = f'{float(row["psnr_db"]):.2f} dB   {float(row["ssim_y"]):.4f} SSIM'
            label(draw, (x, 112), value, 18, GREY, right=True, mono=True)
        draw.rectangle((24, 869, 24 + round(1551*i/(N-1)), 872), fill=TEAL)
        buf = np.array(panel)
        buf[148:580, 24:792] = a[i]
        buf[148:580, 808:1576] = b[i]
        if scene == "interior":
            left, top = 95, 127
        else:
            left, top = 366 - round(282*i/(N-1)), 168
        for x, src in zip((24, 552, 1080), (a,b,ref)):
            crop = src[i, top:top+103, left:left+248]
            buf[642:848, x:x+496] = crop.repeat(2,0).repeat(2,1)
        pipe.stdin.write(buf.tobytes())
    pipe.stdin.close()
    assert pipe.wait() == 0
    for n, name in [(N//2, "mid"), (worst, "worst")]:
        sp.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf", f"select=eq(n\\,{n})",
                "-frames:v", "1", OUT / f"{scene}-{name}.png"], check=True)
    print(scene, video, "lowest PSNR frame", worst)


if __name__ == "__main__":
    make(*sys.argv[1:])
