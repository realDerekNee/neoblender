"""Frame-locked 1080p comparison. Bottom crops contain native-resolution pixels."""

import csv
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw
from score import N, contact, out, source, stream, tmp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare import BG, GOLD, GREY, TEAL, WHITE, label

titles = {
    "classroom": ("01    教室", "课桌反光与遮挡", "Classroom   /   Christophe Seux   /   CC0"),
    "monster": (
        "02    床下怪物",
        "床架边缘与眼睛",
        "Metin Seven   /   Concept by Blake Stevenson   /   CC BY",
    ),
    "motion": ("03    漆球", "接触阴影与地面倒影", "NeoBlender   /   Lacquer ball"),
}


def clip_rect(scene, i):
    if scene == "motion":
        x, y = contact(i)
        return min(1008, max(0, x - 456)), min(680, max(0, y - 200))
    if scene == "monster":
        return 504, 666 - round(232 * i / (N - 1))
    return 958 - round(494 * i / (N - 1)), 674


def still(scene, key, frame, frames):
    ref = Image.open(tmp / f"{scene}-ref256/{frame:03}.png").convert("RGB")
    panel = Image.new("RGB", (1968, 842), BG)
    d = ImageDraw.Draw(panel)
    label(d, (24, 40), titles[scene][0] + "    /    独立参考抽检", 29, bold=True)
    label(d, (1944, 42), f"F{frame:03}    /    1920 × 1080", 20, GREY, mono=True, right=True)
    x, y = clip_rect(scene, frame)
    col = [(24, "原版 64 spp", GOLD), (672, "新方法", TEAL), (1320, "独立参考 256 spp", WHITE)]
    for (left, caption, color), im in zip(col, [*frames, ref]):
        label(d, (left, 106), caption, 22, color, bold=True)
        panel.paste(im.resize((624, 351), Image.Resampling.LANCZOS), (left, 140))
        # Native crop is the middle 624 columns of the review window.
        crop = (x + 144, y + 48, x + 768, y + 352)
        panel.paste(im.crop(crop), (left, 511))
        d.rectangle(
            (left + crop[0] * 0.325, 140 + crop[1] * 0.325, left + crop[2] * 0.325, 140 + crop[3] * 0.325),
            outline=color,
            width=1,
        )
    panel.save(out / f"{scene}-detail.png")


def review(scene, baseline, key):
    title, focus, credit = titles[scene]
    with (out / f"{scene}-truth.csv").open() as f:
        samples = [r for r in csv.DictReader(f) if r["method"] == key]
    worst = int(min(samples, key=lambda r: float(r["psnr"]))["frame"])
    with (out / f"{scene}-summary.csv").open() as f:
        rows = {r["method"]: r for r in csv.DictReader(f)}
    native = out / "sources"
    native.mkdir(exist_ok=True)
    for k in [baseline, key]:
        shutil.copyfile(source(scene, k), native / source(scene, k).name)
    row = rows[key]
    description = f"{row['anchors']} 个视点 × {row['spp']} spp"
    if key == "pool":
        description += "   +   亮度一致区域融合"
    if key == "desks":
        description = "4 段 × 3 视点 × 20 spp    +    课桌 8 / 百叶窗 16 spp"
    if key == "guide":
        description += "   +   逐帧 2 spp 引导"
    if scene == "motion":
        extra = {"cut32": 20, "more": 48, "cache8": 6}.get(key, 16)
        if key.startswith("cut"):
            description = f"4 段 × {int(row['anchors']) // 4} 视点 × {row['spp']} spp"
        description += f"   +   运动区 {extra} spp"
    template = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(template)
    label(d, (32, 38), "NEOBLENDER", 26, bold=True, mono=True)
    label(d, (241, 38), title, 26, bold=True)
    label(d, (1452, 38), "1920 × 1080    /    24 FPS", 19, GREY, mono=True, right=True)
    d.line((32, 76, 1887, 76), "#3b4752", 2)
    for x, caption, color, k in [
        (32, "逐帧路径追踪    /    64 spp", GOLD, baseline),
        (976, description, TEAL, key),
    ]:
        d.rectangle((x, 98, x + 5, 122), fill=color)
        label(d, (x + 18, 110), caption, 23, color, bold=True)
        label(d, (x + 912, 110), f"{float(rows[k]['seconds']):.1f} s", 22, WHITE, mono=True, right=True)
    label(d, (32, 680), focus + "    /    原尺寸局部", 21, bold=True)
    label(d, (1888, 680), credit, 17, GREY, right=True, mono=True)
    video = out / f"{scene}-comparison.mp4"
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-video_size",
            "1920x1080",
            "-pixel_format",
            "rgb24",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-threads",
            "5",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-metadata",
            "comment=" + credit,
            video,
        ],
        stdin=subprocess.PIPE,
    )
    for i, (a, b) in enumerate(zip(stream(scene, baseline), stream(scene, key), strict=True)):
        panel = template.copy()
        draw = ImageDraw.Draw(panel)
        label(draw, (1888, 38), f"FRAME   {i:03d} / 239", 23, WHITE, mono=True, right=True)
        left, top = clip_rect(scene, i)
        rect = (left, top + 22, left + 912, top + 378)
        images = [Image.fromarray(a), Image.fromarray(b)]
        for x, img, color in zip((32, 976), images, (GOLD, TEAL)):
            panel.paste(img.resize((912, 513), Image.Resampling.LANCZOS), (x, 140))
            panel.paste(img.crop(rect), (x, 706))
            x0, y0, x1, y1 = rect
            draw.rectangle(
                (x + 0.475 * x0, 140 + 0.475 * y0, x + 0.475 * x1, 140 + 0.475 * y1), outline=color, width=1
            )
        draw.rectangle((32, 1071, 32 + round(1855 * i / (N - 1)), 1074), fill=TEAL)
        p.stdin.write(panel.tobytes())
        if i == worst:
            still(scene, key, i, images)
    p.stdin.close()
    assert p.wait() == 0
    print(scene, "review complete, reference still at", worst, flush=True)


if __name__ == "__main__":
    review(*sys.argv[1:])
