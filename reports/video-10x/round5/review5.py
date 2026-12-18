"""Render the five gate stills in review order. Never interpolate a camera path."""

import subprocess as sp
import sys

from PIL import Image, ImageDraw
from score5 import cases, here, load, read, reference, metrics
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


def board(scene, i, columns):
    img = Image.new("RGB", (1920, 1080), BG)
    draw = ImageDraw.Draw(img)
    label(draw, (24, 38), "NEOBLENDER", 24, WHITE, mono=True, bold=True)
    label(draw, (216, 37), names[scene] + f"    /    F{i:03}", 26, WHITE, bold=True)
    label(draw, (1896, 38), "指定机位定格     ·     不能判断连续运动和闪烁", 21, GOLD, right=True)
    draw.line((24, 70, 1896, 70), "#394553", 2)
    truth = reference(scene, i)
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
            label(draw, (x + 608, y - 24), f"{zoom}×", 18, GREY, right=True)
            width, height = 608 // zoom, 226 // zoom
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
    spp = load(candidate)[0]["spp"]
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
            here / (prefix + "-gates.mp4"),
        ],
        stdin=sp.PIPE,
    )
    with encoder:
        for i in cases[scene]:
            test = read(candidate, scene, i)[0]
            pic = board(
                scene,
                i,
                [
                    ("原版成片   ·   64 spp", read("film64", scene, i)[0]),
                    (f"光路分离   ·   {spp} spp / 时刻", test),
                    ("独立参考   ·   256 spp", None),
                ],
            )
            pic.save(here / f"{prefix}-F{i:03}.png")
            data = pic.tobytes()
            for _ in range(240 // len(cases[scene])):
                encoder.stdin.write(data)
    assert encoder.returncode == 0


def compare_chains(scene, i, tag):
    from numpy import asarray

    prior = here.parent / "round4/sources" / f"classroom-F{i:03}.png"
    pic = board(
        scene,
        i,
        [
            ("上一轮   ·   自动补样", asarray(Image.open(prior).convert("RGB"))),
            ("本轮   ·   统一按表面移动", read("control9", scene, i)[0]),
            ("本轮   ·   光路分离", read(tag, scene, i)[0]),
        ],
    )
    pic.save(here / f"ablation-F{i:03}.png")


if __name__ == "__main__":
    for key in cases:
        video(key, sys.argv[1])
    for idx in (16, 103):
        compare_chains("classroom", idx, sys.argv[1])
