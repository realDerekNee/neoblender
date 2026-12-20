"""Produce a one-page overview from verified R77 logs and unclipped third-seed films."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from PIL import Image
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_ledger import LIMITS, parse
from trace_panels import TITLES


def main(root):
    d = root / "round77"
    assert (
        0 < load(d / "lease.json")["seconds"] < 600
        and not (d / "discard.json").exists()
    )
    table = parse(root, 77)
    singles = read(d / "seed.csv")
    panel, draw, txt = canvas(2112, 1400)
    txt(46, 57, "NeoBlender    /    两款产品的成片实测", 44, FG, True)
    txt(2068, 57, "第 77 轮    ·    Mac mini    ·    Metal", 25, MINT, False, "rm")
    txt(
        46,
        127,
        "1280 × 720    ·    128 spp 上限    ·    自适应 0.05    ·    OIDN 高质量    ·    独立种子 365 的画面中央",
        25,
        SOFT,
    )
    draw.line((1056, 197, 1056, 1219), fill="#354559", width=2)
    rows = []
    for i, sc in enumerate(SAFE):
        old, mat = [table[sc, m] for m in ("old", "mat")]
        assert all(t["single_passes"] == 3 and t["speedup"] for t in (old, mat))
        x = 46 + 1040 * i
        ms = float(mat["ms"])
        cycle = float(mat["cycles_ms"])
        baseline = float(old["ms"])
        ratio = cycle / ms
        assert abs(ratio - float(mat["speedup"])) < 1e-8
        txt(x, 220, TITLES[sc], 37, FG, True)
        txt(
            x + 964,
            220,
            f"对 Cycles  {ratio:.2f}×     /     对原路径  {baseline / ms:.2f}×",
            30,
            MINT,
            True,
            "rm",
        )
        t = {
            r["mode"]: r
            for r in singles
            if r["scene"] == sc and int(r["seed"]) == pm.seeds[-1]
        }
        ref = root / f"round70/cycles/{sc}_{pm.seeds[-1]}.f32"
        assert pm.digest(ref) == t["mat"]["cy_sha256"]
        frames = [image(ref, 1280, 720)]
        for m in ("old", "mat"):
            p = d / sc / f"{m}_{pm.seeds[-1]}" / "linear.f32"
            assert pm.digest(p) == t[m]["neo_sha256"]
            frames.append(image(p, 1280, 720))
        err = np.sqrt(
            np.mean((frames[2] - frames[0]) ** 2, axis=-1) / np.mean(frames[0] ** 2)
        )
        assert abs(100 * np.sqrt(np.mean(err**2)) - float(mat["third_pct"])) < 2e-4
        for j, label in enumerate(["Cycles", "原路径", "新内核特化", "误差热图"]):
            xx = x + 246 * j
            txt(xx, 307, label, 25, SOFT)
            if j == 3:
                mask = np.clip(err[:, 440:840] / 0.25, 0, 1)
                # Shared scale in units of the full reference RMS, no normalization per crop.
                lut = np.array(
                    [[10, 18, 28], [36, 90, 107], [244, 162, 70], [255, 247, 206]]
                )
                colors = np.stack(
                    [np.interp(mask, [0, 0.18, 0.60, 1], v) for v in lut.T], axis=2
                )
                pic = Image.fromarray(np.rint(colors).astype("uint8")).resize(
                    (224, 403), Image.Resampling.LANCZOS
                )
            else:
                pic = tile(frames[j][:, 440:840], 224, 403)
            panel.paste(pic, (xx, 348))
        for j, v in enumerate([cycle, baseline, ms]):
            txt(x + 246 * j, 794, f"{v:.1f} ms", 26, MINT if j == 2 else FG, j == 2)
        txt(x + 738, 794, f"独立   {float(mat['third_pct']):.2f}%", 24, FG)
        draw.rounded_rectangle((x, 856, x + 962, 1114), 12, fill=PANEL)
        for j, (caption, total) in enumerate(
            [("追踪", "trace_ms"), ("降噪", "denoise_ms"), ("其他", "other_ms")]
        ):
            y = 908 + j * 77
            actual = float(mat[total])
            goal = LIMITS[sc][j]
            txt(x + 23, y, caption, 24, SOFT)
            draw.rounded_rectangle(
                (x + 131, y - 11, x + 131 + round(498 * actual / 850), y + 11),
                3,
                fill=["#87adf7", MINT, GOLD][j],
            )
            txt(x + 926, y, f"{actual:.1f}   /   {goal} ms", 24, FG, False, "rm")
        txt(
            x,
            1170,
            f"均值能量   {float(mat['bias_pct']):+.2f}%      线性   {float(mat['spatial_pct']):.2f}%      两条路径各 3 / 3 通过",
            25,
            FG,
        )
        rows.append(
            {
                "scene": sc,
                "cycles_ms": cycle,
                "old_ms": baseline,
                "mat_ms": ms,
                "vs_cycles": ratio,
                "vs_old": baseline / ms,
                "trace_saved_pct": 100
                * (1 - float(mat["trace_ms"]) / float(old["trace_ms"])),
                "gpu_kernel_ms": mat["gpu_ms"],
                "trace_budget_ms": LIMITS[sc][0],
                "worst_pct": max(
                    float(r["raw_pct"])
                    for r in singles
                    if r["scene"] == sc and r["mode"] == "mat"
                ),
            }
        )
    txt(
        46,
        1260,
        "计时采用热帧中位数。条形旁为实测与 10 倍预算。误差图比较新内核与 Cycles，最亮色从全图参考均方根的 25% 起饱和。",
        24,
        SOFT,
    )
    txt(
        46,
        1338,
        "香水最差单张误差 5.9981%，瓶底倒影局部 8.89%。沿用第 70 轮 Cycles 实测。两景通过全图门槛，尚未达到 10 倍。",
        25,
        GOLD,
    )
    panel.save(d / "overview.png")
    save(d / "overview.csv", rows)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
