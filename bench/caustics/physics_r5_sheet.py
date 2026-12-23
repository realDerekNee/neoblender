"""Draw R5's public f02 replay from unfiltered linear films. Run physics_r5.py score first."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

from physics_r5 import OUT, SOURCES, read
from sheets import gold, ink, muted, sheet, teal, text


def film(folder: Path, i: int):
    data = np.fromfile(folder / f"f02_{i}.f32", dtype="<f4").reshape(360, 640, 3).astype(np.float64)
    if not np.all(np.isfinite(data)):
        raise ValueError("Incomplete film")
    return data


def check():
    frames = OUT / "formal/renders/f02"
    ref = sum(film(frames / "reference", i) for i in (0, 1)) / 2
    energy = np.mean(ref)
    results = {label: read(OUT / label / "replay.json") for label in SOURCES}
    if any(res["speedup"] is not None for res in results.values()):
        raise ValueError("No time comparison on a known regression")
    seeds = read(OUT / "formal/scenes.json")["seeds"]
    rows, example = [], None
    for i, seed in enumerate(seeds):
        old, new = (results[k]["rows"][i] for k in ("before", "ported"))
        if old["seed"] != seed or new["seed"] != seed or new["cycles"] != old["cycles"]:
            raise ValueError("Different seeds or Cycles control")
        samples = [film(frames / "target/cycles", i)]
        for k in ("before", "ported"):
            samples.append(film(OUT / k / "product" / SOURCES[k][0], i))
        row = dict(seed=seed)
        for key, a, scores in zip(("cycles", "before", "ported"), samples, (new["cycles"], old["neo"], new["neo"])):
            err = np.sqrt(np.mean((a - ref) ** 2) / np.mean(ref**2))
            for recomputed, field in ((err, "nrmse"), (np.mean(a) / energy - 1, "energy")):
                if abs(recomputed - scores[field]) > 1e-10:
                    raise ValueError(f"Disagreement for {seed}, {key}, {field}")
                row[f"{key}_{field}_pct"] = 100 * recomputed
            row[f"{key}_failures"] = " ".join(scores["failed"])
        for key, trial in (("before", old), ("ported", new)):
            row[f"{key}_excess_pp"] = 100 * trial["excess"]
            row[f"{key}_clip_gap_pp"] = 100 * abs(trial["neo"]["clipped"] - trial["cycles"]["clipped"])
        rows.append(row)
        if i == 0:
            example = (ref, *samples)
    return rows, example


def display(x):
    # One common exposure for all four panels. No filter on the crops or the scoring paths.
    y = np.maximum(x, 0)
    y = y / (1 + y)
    rgb = np.where(y <= 0.0031308, 12.92 * y, 1.055 * y ** (1 / 2.4) - 0.055)
    return Image.fromarray(np.uint8(np.clip(np.rint(255 * rgb), 0, 255)))


def make_sheet(rows, example):
    canvas, draw = sheet(1712, 1050)
    text(draw, (36, 23), "R5    /    23 盏彩色面灯的选灯噪声", 31, bold=True)
    text(draw, (36, 78), f"f02   ·   种子 {rows[0]['seed']}   ·   Metal   ·   640 × 360   ·   产品档   ·   无自适应、无降噪", 19, muted)
    titles = ("Cycles    2 × 1024 参考均值", "Cycles    128 spp", "移植前    128 spp", "移植后    128 spp")
    colors = (ink, ink, gold, teal)
    box = (220, 175, 420, 245)
    for i, (a, title, color) in enumerate(zip(example, titles, colors)):
        x = 32 + 416 * i
        text(draw, (x, 126), title, 22, color, True)
        canvas.paste(display(a).resize((400, 225), Image.Resampling.LANCZOS), (x, 168))
        if i == 0:
            draw.rectangle(tuple(round(n * 5 / 8) + offset for n, offset in zip(box, (x, 168, x, 168))), outline=gold)
        crop = a[box[1] : box[3], box[0] : box[2]]
        canvas.paste(display(crop).resize((400, 140), Image.Resampling.NEAREST), (x, 439))
        if i:
            ref = example[0][box[1] : box[3], box[0] : box[2]]
            diff = np.abs(crop - ref) * 12
            canvas.paste(display(diff).resize((400, 140), Image.Resampling.NEAREST), (x, 606))
    text(draw, (34, 402), "框内同一局部放大 2 倍", 18, muted)
    text(draw, (34, 628), "右侧为局部绝对误差", 21, bold=True)
    text(draw, (34, 668), "线性 RGB 各通道乘 12 后显示", 17, muted)
    text(draw, (34, 699), "下表按原始全帧计算", 17, muted)
    cols = (34, 320, 582, 858, 1114, 1416)
    headings = ("种子", "Cycles NRMSE", "移植前 NRMSE", "移植后 NRMSE", "移植前超额", "移植后超额")
    for x, title in zip(cols, headings):
        text(draw, (x, 770), title, 19, muted)
    for i, r in enumerate(rows):
        y = 812 + i * 46
        draw.line((32, y - 6, 1680, y - 6), "#2c3a4d")
        values = [
            str(r["seed"]),
            *(f"{r[k+'_nrmse_pct']:.3f}%" for k in ("cycles", "before", "ported")),
            *(f"{r[k+'_excess_pp']:+.3f} 个百分点" for k in ("before", "ported")),
        ]
        for x, v, color in zip(cols, values, (ink, ink, gold, teal, gold, teal)):
            text(draw, (x, y), v, 21, color)
    text(draw, (34, 974), "超额为 Neo 减同预算 Cycles，各种子上限为 +0.500 个百分点。完整判据还包括能量、钳制、暗部、分块误差及孤立亮点。", 18, muted)
    text(draw, (34, 1007), "同一曝光，显示使用 x / (1 + x) 和 sRGB。回放已公开题面，不能用来计算正式留出速度。", 17, muted)
    canvas.save(OUT / "f02.png")


if __name__ == "__main__":
    data, frames = check()
    with (OUT / "f02.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    make_sheet(data, frames)
