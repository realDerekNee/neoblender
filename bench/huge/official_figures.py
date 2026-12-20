"""No retouching. Original Blender PNGs, plus nearest-neighbour night crops."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw
from project_score import BASE, ROIS, TITLES
from score import ROOT, put

BG = "#0f1822"
CYAN = "#6ae7cb"
DIM = "#afc7dd"
WARM = "#ffca7c"


def night(out):
    d = json.loads((out / "night.json").read_text())
    with (out / "night-227.csv").open() as f:
        pixels = {(int(r["x"]), int(r["y"])): r for r in csv.DictReader(f)}
    if len(pixels) != d["original"]:
        raise ValueError("missing pixel")
    views = [
        Image.open(p).convert("RGB")
        for p in [
            ROOT / "r2ref/night/cycles/c512.png",
            ROOT / "r2check/night/neo/n512.png",
            BASE / "c8192.png",
            BASE / "n8192.png",
        ]
    ]
    canvas = Image.new("RGB", (1710, 1820), BG)
    draw = ImageDraw.Draw(canvas)
    put(
        draw,
        (55, 30),
        "NEOBLENDER   /   03    夜城    ·    亮点逐像素复核",
        26,
        CYAN,
        True,
    )
    put(draw, (53, 81), f"{d['original']} 个坐标都能看到发光几何", 45, bold=True)
    frame = views[2].resize((1024, 576), Image.Resampling.LANCZOS)
    canvas.paste(frame, (55, 170))
    for x, y in pixels:
        a, b = 55 + (x + 0.5) * 1024 / 1920, 170 + (y + 0.5) * 576 / 1080
        draw.ellipse((a - 3, b - 3, a + 3, b + 3), outline=WARM, width=1)
    put(
        draw,
        (55, 760),
        "Cycles  8192 spp   /   圆圈标出原来仅 Neo 触发孤立亮点阈值的像素。",
        23,
        DIM,
    )
    put(draw, (1120, 179), "512 spp   /   Cycles 未触发的原因", 26, CYAN, True)
    for i, (key, title) in enumerate(
        [
            ("local", "没超过局部中位数的 8 倍"),
            ("global", "没超过全图均值的 2 倍"),
            ("both", "两条都没超过"),
            ("neighbor", "旁边还有亮点，未被判为孤立"),
        ]
    ):
        y = 245 + i * 67
        put(draw, (1120, y), str(d["reasons"][key]), 30, bold=True)
        put(draw, (1210, y + 3), title, 24, DIM)
    put(draw, (1120, 533), "8192 spp   /   原坐标重新计数", 26, CYAN, True)
    for i, (k, label) in enumerate(
        [
            ("both8", "两边都触发"),
            ("none8", "两边都没触发"),
            ("neo8", "仅 Neo"),
            ("cycles8", "仅 Cycles"),
        ]
    ):
        x, y = 1120 + i % 2 * 265, 604 + i // 2 * 72
        put(draw, (x, y), str(d[k]), 28, bold=True)
        put(draw, (x + 72, y + 3), label, 21, DIM)
    for i, name in enumerate(
        ["Cycles   512", "Neo   512", "Cycles   8192", "Neo   8192"]
    ):
        put(draw, (54 + 292 * i, 836), name, 26, CYAN if i % 2 else DIM, True)
    put(draw, (1255, 836), "相同像素的线性 RGB 均值", 24, DIM, True)
    for j, (x, y, case) in enumerate(
        [
            (1282, 189, "窗户    /    局部阈值"),
            (464, 44, "窗户    /    全图阈值"),
            (1027, 1027, "路灯    /    局部阈值"),
        ]
    ):
        row = pixels[x, y]
        yy = 893 + j * 299
        for i, src in enumerate(views):
            xx = 55 + 292 * i
            tile = src.crop((x - 12, y - 12, x + 13, y + 13)).resize(
                (275, 275), Image.Resampling.NEAREST
            )
            canvas.paste(tile, (xx, yy))
            draw.rectangle(
                (xx + 130, yy + 130, xx + 144, yy + 144), outline=WARM, width=2
            )
        put(draw, (1255, yy + 3), case, 27, bold=True)
        put(
            draw,
            (1255, yy + 48),
            f"({x}, {y})     覆盖率 {100 * float(row['coverage']):.1f}%",
            23,
            DIM,
        )
        for i, s in enumerate(["512", "8192"]):
            c, n = float(row["cycles" + s]), float(row["neo" + s])
            put(
                draw,
                (1255, yy + 112 + i * 54),
                f"{s:>4}     {c:.4f}   /   {n:.4f}    {(n / c - 1) * 100:+.2f}%",
                23,
                CYAN if i else DIM,
            )
        put(draw, (1255, yy + 224), "Cycles   /   Neo       相对差", 22, DIM)
    canvas.save(out / "night.png")


def pairs(out, scenes):
    pad = 54
    w = 1000
    board = Image.new("RGB", (2 * w + 2 * pad + 24, 188 + len(scenes) * 615), BG)
    draw = ImageDraw.Draw(board)
    put(
        draw,
        (pad, 26),
        "NEOBLENDER     /     03     +     METAL RT     /     32 spp",
        27,
        CYAN,
        True,
    )
    put(draw, (pad, 75), "Cycles 原版", 39, bold=True)
    put(draw, (pad + w + 24, 75), "Cycles 采用快速构建 BVH 策略", 39, CYAN, True)
    put(
        draw,
        (pad, 139),
        "原工程、原镜头、相同种子，均由 Cycles 着色和追踪。右侧只改变 Metal 加速结构的构建偏好。",
        24,
        DIM,
    )
    for j, k in enumerate(scenes):
        y = 186 + j * 615
        data = json.loads((out / (k + ".json")).read_text())
        sx, sy = data["settings"]["res"]
        title = TITLES[k]
        label = "    /    同片补图版" if k == "barber" else ""
        put(
            draw,
            (pad, y),
            f"{j + 1:02}     {title}{label}     /     {sx} × {sy}     /     F{data['settings']['frame']}",
            27,
            DIM,
            True,
        )
        crops = []
        for i, backend in enumerate(["cycles", "hybrid"]):
            src = Image.open(BASE / "main" / k / backend / "32-17431.png").convert(
                "RGB"
            )
            h = round(w * sy / sx)
            board.paste(
                src.resize((w, h), Image.Resampling.LANCZOS),
                (pad + i * (w + 24), y + 51 + (500 - h) // 2),
            )
            crops.append(src.crop(ROIS[k]))
            cost = data[["cycles", "policy"][i]]
            kind = "第二帧" if data["paired_only"] else "稳态"
            put(
                draw,
                (pad + i * (w + 24), y + 559),
                f"首帧 {cost['first_ms'] / 1000:.3f} s      {kind} {cost['steady_ms'] / 1000:.3f} s      BVH {cost['bvh_ms']:.1f} ms",
                23,
                CYAN if i else DIM,
            )
        a, b = crops
        detail = Image.new("RGB", (a.width * 2 + 22, a.height + 80), BG)
        detail.paste(a, (0, 80))
        detail.paste(b, (a.width + 22, 80))
        d = ImageDraw.Draw(detail)
        put(d, (10, 22), title + "   /   Cycles", 27, bold=True)
        put(d, (a.width + 32, 22), "Cycles   /   快速构建 BVH", 27, CYAN, True)
        detail.save(out / f"{k}-detail.png")
    board.save(out / "comparison.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("scenes", nargs="*")
    args = ap.parse_args()
    night(args.out)
    if args.scenes:
        pairs(args.out, args.scenes)
