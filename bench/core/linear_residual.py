"""Locate spatial errors without adjusting any score or exposure per engine."""

import csv
import math
import sys
from pathlib import Path

import numpy as np
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, load, tile
from product_metal import seeds, subjects


def inspect(stage, variant):
    adaptive = variant == "pilot"
    inputs = load(stage / "cycles/plan.json")["cases"]
    (shape,) = {(v["w"], v["h"]) for v in inputs.values()}
    w, h = shape
    interrupted = stage.name == "round54"
    if interrupted:
        assert load(stage / "discarded/completed.json") == ["product_candidate"]
        assert (
            "DISCARD Metal command buffer error"
            in (stage / "discarded/mgb2.log").read_text()
        )
    elif adaptive:
        assert 0 < load(stage / "lease.json")["seconds"] < 600
    else:
        assert 0 < load(stage / "candidate/lease.json")["seconds"] < 600
    panel, draw, text = canvas(1960, 1470)
    text(40, 59, "误差集中在哪里", 41, FG, True)
    text(
        1915,
        59,
        "已弃时    /    仅作画质分析"
        if interrupted
        else ("自适应采样" if adaptive else "固定采样"),
        26,
        MINT,
        True,
        "rm",
    )
    text(
        41,
        117,
        "前两种子的平均图。每行按线性 RGB 平方误差选出最差的 128 × 128 区域，右侧放大 3 倍。所有图用 x/(1+x) 后转 sRGB。",
        22,
        SOFT,
    )
    for j, caption in enumerate(
        ["Cycles", "新内核", "绝对差 × 4", "局部 · Cycles", "局部 · 新内核"]
    ):
        text(211 + 384 * j, 178, caption, 22, FG, True, "mm")
    rows = []
    for i, scene in enumerate(subjects):
        keys = [f"{scene}_{n}" for n in seeds]

        def get(key):
            neo = image(stage / variant / key / "linear.f32", w, h).astype(np.float64)
            cy = image(stage / "cycles" / (key + ".f32"), w, h).astype(np.float64)
            return neo, cy

        a, b = get(keys[0])
        c, d = get(keys[1])
        x, y = (a + c) / 2, (b + d) / 2
        e = x - y
        rms = math.sqrt(np.mean(y * y))
        noise = 50 * math.sqrt(np.mean((a - c) ** 2) + np.mean((b - d) ** 2)) / rms
        # Search all 128x128 windows on a 16-pixel lattice.
        block = np.sum(e * e, axis=2).reshape(h // 16, 16, w // 16, 16).sum((1, 3))
        sums = np.lib.stride_tricks.sliding_window_view(block, (8, 8)).sum((-1, -2))
        iy, ix = np.unravel_index(sums.argmax(), sums.shape)
        sx, sy = int(ix * 16), int(iy * 16)
        crop = np.s_[sy : sy + 128, sx : sx + 128]
        share = 100 * sums[iy, ix] / block.sum()
        u, v = get(keys[2])
        relative = 100 * math.sqrt(np.mean(e * e)) / rms
        errors = [100 * (p.sum() / q.sum() - 1) for p, q in [(a, b), (c, d), (u, v)]]
        rows.append(
            {
                "scene": scene,
                "variant": variant,
                "nrmse_pct": relative,
                "half_difference_rss_pct": noise,
                "crop_x": sx,
                "crop_y": sy,
                "crop_size": 128,
                "squared_error_share_pct": share,
                "crop_mean_bias_pct": 100 * e[crop].sum() / y[crop].sum(),
                "full_bias_pct": 100 * e.sum() / y.sum(),
                **{f"mean_{k}_pct": v for k, v in zip(seeds, errors)},
            }
        )
        top = 211 + i * 407
        for j, frame in enumerate([y, x, 4 * abs(e)]):
            tile_x = 31 + 384 * j
            panel.paste(tile(frame, 360, 203), (tile_x, top + 10))
            x0 = tile_x + round(360 * sx / w)
            y0 = top + 10 + round(203 * sy / h)
            draw.rectangle(
                (x0, y0, x0 + round(360 * 128 / w), y0 + round(203 * 128 / h)),
                outline=GOLD,
                width=2,
            )
        for j, frame in enumerate([y, x]):
            panel.paste(tile(frame[crop], 381, 381), (1170 + 384 * j, top))
        text(39, top + 265, ["手机", "香水", "音箱"][i], 27, FG, True)
        text(202, top + 265, f"全图误差 {relative:.2f}%", 23, SOFT)
        text(530, top + 265, f"估计噪声 {noise:.2f}%", 23, SOFT)
        text(858, top + 265, f"均值偏差 {rows[-1]['full_bias_pct']:+.2f}%", 23, SOFT)
        text(
            39,
            top + 333,
            f"框选位置  ({sx}, {sy})    ·    占全图平方误差 {share:.1f}%    ·    框内均值偏差 {rows[-1]['crop_mean_bias_pct']:+.2f}%",
            23,
            GOLD,
        )
    text(
        42,
        1440,
        "噪声来自两端种子半差的均方根合成值，只用来判断误差的量级，未从验收分数中扣除。",
        21,
        SOFT,
    )
    panel.save(stage / "residual.png")
    with (stage / "residual.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    number = sys.argv[2]
    inspect(
        Path(sys.argv[1]) / ("round" + number),
        {"54": "queued", "56": "queued", "57": "pilot"}[number],
    )
