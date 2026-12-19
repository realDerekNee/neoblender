"""Compose native images, nearest-neighbour crops and fixed-scale residuals."""

import csv

import numpy as np
from PIL import Image
from sheets import gold, muted, openpng, sheet, teal, text
from transport_score import blur, load, out, ref, root


def read():
    with (root / "scores.csv").open() as f:
        return {(r["tag"], int(r["spp"])): r for r in csv.DictReader(f)}


def image(row):
    return ref.folder / "ref.png" if row is None else out / row["png"]


def crop(path, window, scale):
    x, y, u, v = window
    return openpng(path).crop(window).resize(((u - x) * scale, (v - y) * scale), Image.Resampling.NEAREST)


def compare(file, title, subtitle, items):
    cols = 3
    cw = 532
    rh = 712
    canv, d = sheet(40 + cw * cols, 124 + rh * ((len(items) + cols - 1) // cols))
    text(d, (26, 16), title, 27, bold=True)
    text(d, (26, 60), subtitle, 17, muted)
    text(
        d,
        (26, 88),
        "上排为原图桌面裁区 ×3，下面为同区低频亮度残差 ×8。偏亮为暖色，偏暗为蓝色，参考取 Cycles 8192 A。",
        16,
        muted,
    )
    for i, (name, row) in enumerate(items):
        x, y = 26 + cw * (i % cols), 131 + rh * (i // cols)
        p = image(row)
        text(d, (x, y), name, 21, teal if i == 0 else gold if i + 1 == len(items) else "#e7edf5", True)
        if row:
            ms = f"{float(row['ms']):.0f} ms" if row["ms"] else "不计时"
            info = f"{row['spp']} spp  ·  {ms}  ·  桌面 {float(row['secondary']):.2f} / 低频 {float(row['table_lp']):.2f} dB"
        else:
            info = "8192 spp  ·  无降噪  ·  非自适应  ·  种子 117"
        text(d, (x, y + 36), info, 16, muted)
        canv.paste(crop(p, (312, 251, 480, 354), 3), (x, y + 67))
        v = blur(load(p) - ref.r)[251:354, 312:480] @ np.array([0.2126, 0.7152, 0.0722])
        rgb = np.maximum(0, v[..., None]) * [1.0, 0.54, 0.18] + np.maximum(0, -v[..., None]) * [
            0.22,
            0.67,
            1.0,
        ]
        diff = Image.fromarray(np.uint8(255 * np.clip(rgb * 8, 0, 1))).resize(
            (504, 309), Image.Resampling.NEAREST
        )
        canv.paste(diff, (x, y + 377))
    canv.save(root / file)


def native(file, title, items):
    canvas, d = sheet(1352, 80 + 438 * ((len(items) + 1) // 2))
    text(d, (24, 18), title, 26, bold=True)
    for i, (label, r) in enumerate(items):
        x, y = 24 + 664 * (i % 2), 73 + 438 * (i // 2)
        text(d, (x, y), label, 20, teal if i == 0 else "#e7edf5", True)
        tag = (
            "8192 spp  ·  无降噪  ·  种子 117"
            if not r
            else f"{r['spp']} spp  ·  {r['denoiser']}  ·  种子 {r['seed']}"
        )
        text(d, (x, y + 31), tag, 16, muted)
        canvas.paste(openpng(image(r)), (x, y + 59))
    canvas.save(root / file)


def raw_pairs(samples):
    # Never infer variance from the residual against a single noisy reference.
    pairs = []
    for (a, n), row in samples.items():
        if not a.endswith("-42"):
            continue
        b = a[:-3] + "-171"
        if (b, n) not in samples:
            continue
        p = load(image(row))
        q = load(image(samples[b, n]))
        e = np.mean((p - q) ** 2, axis=-1) / 2
        pairs.append(
            {
                "spec": a[:-3],
                "spp": n,
                "full": e.mean(),
                "glass": e[23:267, 173:359].mean(),
                "table": e[251:354, 312:480].mean(),
                "streak": e[272:348, 354:467].mean(),
            }
        )
    if pairs:
        with (root / "variance.csv").open("w") as f:
            w = csv.DictWriter(f, list(pairs[0]))
            w.writeheader()
            w.writerows(pairs)


if __name__ == "__main__":
    r = read()
    raw_pairs(r)
    ref_a = ("Cycles 8192  ·  A", None)
    if ("independent", 8192) in r:
        ref_b = ("Cycles 8192  ·  B", r["independent", 8192])
        native("reference.png", "参考噪声检查    /    两个独立种子 · 640 × 360 原像素对照", [ref_a, ref_b])
