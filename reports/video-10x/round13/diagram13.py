"""Independent pixel differences before and after continuous x264, at the same crop."""

from reel13 import p, t, label, ink, teal, white, muted, gold, rose
from PIL import Image, ImageDraw
import json
import csv
import numpy as np
import subprocess as sp


def delivered(k, i):
    data = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-threads",
            "2",
            "-i",
            t / (k + ".mp4"),
            "-vf",
            f"select=eq(n\\,{i})",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(data, "u1").reshape(1080, 1920, 3)


def render():
    evidence = json.loads((p / "cone-codec.json").read_text())
    rows = list(csv.DictReader((p / "cone-causality.csv").open()))
    image = Image.new("RGB", (1920, 1330), ink)
    pen = ImageDraw.Draw(image)
    label(pen, (30, 44), "NEOBLENDER   /   13", 26, teal, mono=True, bold=True)
    label(pen, (480, 43), "松果    ·    同一像素在连续编码前后的变化", 32, white, bold=True)
    label(pen, (1890, 44), "R12     64 spp   /   64 spp", 23, muted, mono=True, right=True)
    pen.line((30, 85, 1890, 85), "#35535a", 3)
    for x, name, col in [
        (30, "原版局部    /    1:1", white),
        (658, "渲染输出差值    /    亮点为相差 1 级", teal),
        (1286, "解码后差值    /    放大 16 倍", gold),
    ]:
        label(pen, (x, 128), name, 24, col, bold=True)
    crop = np.s_[389:677, 658:1262, :3]
    for j, i in enumerate((16, 103, 229)):
        top = 169 + 367 * j
        data = evidence[str(i)]
        row = rows[j]
        raw = [np.asarray(Image.open(p / f"cone-F{i:03}-{a}.png"))[crop] for a in [0, 1]]
        enc = [delivered(k, i)[crop] for k in ["cone-64", "cone"]]

        def heat(arr, gain):
            delta = np.abs(arr[1].astype("i2") - arr[0]).max(2)
            return Image.fromarray(np.minimum(gain * delta.astype("i4"), 255).astype("u1")).convert("RGB")

        for x, view in [(30, Image.fromarray(enc[0])), (658, heat(raw, 255)), (1286, heat(enc, 16))]:
            image.paste(view, (x, top))
        label(pen, (30, top + 322), f"F{i:03}", 24, white, bold=True, mono=True)
        label(pen, (122, top + 322), "中央 MAE 增量", 21, muted)
        label(
            pen,
            (319, top + 322),
            f"{float(row['delivered']):+.6f}",
            21,
            rose if float(row["delivered"]) > 0 else teal,
            mono=True,
        )
        for x, k in [(658, "raw"), (1286, "encoded")]:
            label(
                pen,
                (x, top + 322),
                f"全帧变化   {data[k]['count']:,} 像素      峰值   {data[k]['worst']}",
                21,
                muted,
            )
    pen.line((30, 1270, 1890, 1270), "#35535a", 2)
    label(pen, (30, 1299), "Sprite Fright   /   Blender Studio    ·    CC BY    ·    道具改编", 19, muted)
    label(
        pen,
        (1890, 1299),
        "差值取 RGB 三通道绝对差最大值    ·    对照原版与第 12 轮特化    ·    中央误差另按亮度计算",
        19,
        muted,
        right=True,
    )
    image.save(p / "cone-codec.png")


if __name__ == "__main__":
    render()
