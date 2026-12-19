"""Build the native proof sheet at the measured tier, including pixel-size crops."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit import HALVES, SEEDS
from PIL import Image, ImageDraw
from project_score import BASE, TITLES
from score import ROOT, put

BG = "#0c1521"
FG = "#ebeff4"
MUTED = "#adc0d0"
TEAL = "#7ce5c8"
CROPS = {
    "spring": [("头发和皮肤", (683, 91)), ("小狗背光毛发", (1200, 486))],
    "junk": [("蒸汽和阴影", (315, 481)), ("头盔和脸部", (1152, 198))],
}


def load_frame(path):
    with Image.open(path) as f:
        return f.convert("RGB")


def pair(dest, key, images, frame):
    w, h = images[0].size
    if images[1].size != (w, h):
        raise ValueError("mismatched frames")
    canvas = Image.new("RGB", (w * 2 + 76, h + 142), BG)
    d = ImageDraw.Draw(canvas)
    for i, (im, engine, col) in enumerate(
        zip(
            images,
            ["Cycles    /    Metal RT", "NeoBlender    /    原生 Metal"],
            [FG, TEAL],
            strict=True,
        )
    ):
        x = 28 + (w + 20) * i
        put(d, (x, 16), f"{TITLES[key]}      ·      {engine}", 42, col, True)
        put(
            d,
            (x, 73),
            f"第 {frame} 帧     /     {w} × {h}     /     32 spp     /     seed {SEEDS[0]}     /     原工程合成",
            24,
            MUTED,
        )
        canvas.paste(im, (x, 114))
    canvas.save(dest / f"{key}-pair.png")


def render(dest, stages, cycles_prefix=""):
    main = Image.new("RGB", (2224, 1460), BG)
    d = ImageDraw.Draw(main)
    put(d, (40, 23), "官网工程    /    原生渲染对照", 44, FG, True)
    put(
        d,
        (1340, 36),
        f"{cycles_prefix.upper() or 'R4'}     ·     Metal RT     ·     32 spp     ·     关闭降噪和自适应",
        24,
        MUTED,
    )
    detail = Image.new("RGB", (1888, 1600), BG)
    a = ImageDraw.Draw(detail)
    put(a, (34, 23), "原始像素裁切    /    32 spp", 39, FG, True)
    put(
        a,
        (862, 37),
        "左右使用同一像素坐标和原始显示变换，未锐化。下载后按 100% 检查。",
        23,
        MUTED,
    )
    for i, (key, tag) in enumerate(stages.items()):
        ref = BASE / (cycles_prefix + "main") / key / "cycles"
        images = [
            load_frame(ref / f"32-{SEEDS[0]}.png"),
            load_frame(ROOT / "r4" / tag / key / "0.png"),
        ]
        settings = json.loads((ref / "result.json").read_text())["transport"]
        pair(dest, key, images, settings["frame"])
        w, h = images[0].size
        top = 102 + 665 * i
        put(
            d,
            (40, top),
            f"{TITLES[key]}    /    第 {settings['frame']} 帧",
            30,
            FG,
            True,
        )
        put(
            d,
            (1518, top + 4),
            f"{w} × {h}     ·     Filmic     ·     {settings['look']}",
            23,
            MUTED,
        )
        refcrop = []
        for j, (im, label, col) in enumerate(
            zip(images, ["Cycles", "NeoBlender 原生"], [MUTED, TEAL], strict=True)
        ):
            x = 40 + j * 1080
            put(d, (x, top + 49), label, 25, col, True)
            main.paste(
                im.resize((1064, round(h * 1064 / w)), Image.Resampling.LANCZOS),
                (x, top + 92),
            )
            for idx, (caption, (u, v)) in enumerate(CROPS[key]):
                left = 34 + j * 922 + idx * 457
                y = 102 + 754 * i
                put(a, (left, y), f"{TITLES[key]}   /   {caption}", 24, FG, True)
                put(a, (left, y + 38), label, 22, col)
                crop = im.crop((u, v, u + 440, v + 286))
                detail.paste(crop, (left, y + 82))
                put(
                    a,
                    (left, y + 384),
                    "Cycles 128 参考 A、B 显示均值"
                    if not j
                    else "NeoBlender 32 与左侧参考的绝对差 × 4",
                    19,
                    MUTED,
                )
                if j:
                    other = Image.fromarray(
                        np.clip(
                            np.abs(
                                np.array(crop, dtype=np.int16)
                                - np.array(refcrop[idx], dtype=np.int16)
                            )
                            * 4,
                            0,
                            255,
                        ).astype("uint8")
                    )
                else:
                    high = [
                        load_frame(ref / f"128-{s}.png").crop((u, v, u + 440, v + 286))
                        for s in HALVES
                    ]
                    other = Image.blend(high[0], high[-1], 0.5)
                    refcrop.append(other)
                detail.paste(other, (left, y + 420))
    main.save(dest / "comparison.png")
    detail.save(dest / "details.png")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--spring", default="cfinal32")
    cli.add_argument("--junk", default="cfinal32")
    cli.add_argument("--cycles-prefix", default="")
    opt = cli.parse_args()
    render(opt.dest, {"spring": opt.spring, "junk": opt.junk}, opt.cycles_prefix)
