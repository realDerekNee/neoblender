"""Render the five gate stills in review order. Never interpolate a camera path."""

import subprocess as sp
import numpy as np

from PIL import Image, ImageDraw
from assess6 import cases, here, read, metrics, luma
from zipfile import ZipFile
from compare import label, BG, GOLD, TEAL, WHITE, GREY

credits = {
    "classroom": "Classroom   /   Christophe Seux   /   CC0",
    "blind": "Race Spaceship   /   Alessandro Chiffi   /   ONdata Studio   /   CC BY",
}
crops = {
    "classroom": [("前排倒影", 1312, 844, 1), ("右窗", 1312, 154, 1)],
    "blind": [("舱盖与金属边", 1110, 310, 1), ("局部金属高光", 1148, 398, 2)],
}
names = {"classroom": "Classroom", "blind": "Race Spaceship"}


def board(scene, i, columns, stage, truth):
    img = Image.new("RGB", (1920, 1080), BG)
    draw = ImageDraw.Draw(img)
    label(draw, (24, 38), "NEOBLENDER", 24, WHITE, mono=True, bold=True)
    label(draw, (216, 37), names[scene] + f"    /    F{i:03}    /    " + stage, 26, WHITE, bold=True)
    label(draw, (1896, 38), "指定机位定格     ·     不能判断连续运动和闪烁", 21, GOLD, right=True)
    draw.line((24, 70, 1896, 70), "#394553", 2)
    for j, (title, pixels) in enumerate(columns):
        x = 24 + j * 632
        color = [GOLD, TEAL, WHITE][j]
        label(draw, (x, 100), title, 23, color, bold=True)
        if pixels is not None:
            score = metrics(pixels, truth, scene)[0]["psnr"]
            label(draw, (x + 608, 100), f"{score:.2f} dB", 20, color, mono=True, right=True)
        frame = Image.fromarray(pixels if pixels is not None else truth)
        img.paste(frame.resize((608, 342), Image.Resampling.LANCZOS), (x, 126))
        for k, (caption, left, top, zoom) in enumerate(crops[scene]):
            y = 515 + 278 * k
            label(draw, (x, y - 24), caption, 20, [TEAL, GOLD][k])
            width, height = 608 // zoom, 226 // zoom
            note = f"{zoom}×"
            if pixels is not None:
                sl = np.s_[top : top + height, left : left + width]
                diff = np.abs(luma(pixels[sl].astype("f")) - luma(truth[sl].astype("f")))
                note = f"MAE  {diff.mean():.3f}     /     {zoom}×"
            label(draw, (x + 608, y - 24), note, 18, GREY, mono=True, right=True)
            tile = frame.crop((left, top, left + width, top + height))
            img.paste(tile.resize((608, 226), Image.Resampling.NEAREST), (x, y))
            u, v = x + round(left * 608 / 1920), 126 + round(top * 342 / 1080)
            draw.rectangle(
                (u, v, u + round(width * 608 / 1920), v + round(height * 342 / 1080)),
                outline=[TEAL, GOLD][k],
                width=2,
            )
    label(draw, (24, 1050), credits[scene], 17, GREY)
    label(draw, (1896, 1050), "RGB PSNR    /    256 spp   ·   1920 × 1080", 18, GREY, right=True)
    return img


def video(scene, candidate):
    prefix = "ship" if scene == "blind" else scene
    encoder = sp.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1920x1080",
            "-framerate",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "14",
            "-threads",
            "4",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            here / (prefix + ".mp4"),
        ],
        stdin=sp.PIPE,
    )
    with encoder:
        for i in sorted(cases[scene]):
            truth = read("truth", scene, i)[0]
            delivery, raw = read(candidate, scene, i, True)
            cards = [
                (
                    "交付画面",
                    "",
                    [
                        ("原版成片   ·   64 spp", read("film64", scene, i)[0]),
                        ("本轮   ·   分层积分", delivery),
                        ("独立参考   ·   256 spp", None),
                    ],
                ),
                (
                    "编码前",
                    "-raw",
                    [
                        ("原版   ·   64 spp", read("base64", scene, i)[1]),
                        ("本轮   ·   分层积分", raw),
                        ("上轮   ·   光路分离", read("hold17", scene, i)[1]),
                    ],
                ),
            ]
            for stage, suffix, columns in cards:
                pic = board(scene, i, columns, stage, truth)
                if not suffix or i in (103, 201):
                    pic.save(here / f"{prefix}-F{i:03}{suffix}.png")
                data = pic.tobytes()
                for _ in range(120 // len(cases[scene])):
                    encoder.stdin.write(data)
    assert encoder.returncode == 0


if __name__ == "__main__":
    with ZipFile(here / "exports.zip") as z:
        tag = z.read("raw.txt").decode().splitlines()[0]
    for scene in cases:
        video(scene, tag)
