"""Offline diagnostics for the exact static product acceptance inputs."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from PIL import Image
from product_linear import image, load, tile
from trace_breakdown import SAFE
from trace_panels import TITLES, png


def diagnostics(d):
    errors = []
    budgets = []
    files = []
    panel, _, text = canvas(2000, 1064)
    text(38, 50, "哪里影响了验收", 40, FG, True)
    text(
        1960,
        51,
        "720p   ·   两种子线性均值   ·   中央 512 × 576 原像素裁切后等比缩放",
        22,
        SOFT,
        False,
        "rm",
    )
    for i, label in enumerate(
        ["Cycles", "优化追踪", "差值绝对值 × 8", "第三种子差值 × 8"]
    ):
        text(40 + i * 490, 123, label, 25, FG, True)
    for j, scene in enumerate(SAFE):
        for name in ("old", "base", "fast"):
            tasks = []
            for seed in pm.seeds:
                path = d / scene / f"{name}_{seed}"
                r = load(path / "actual.json")
                i = r["ms"].index(median(r["ms"]))
                part = (path / "gpu.log").read_text().split("hb: metal wf")[i + 1]
                gaps = int(re.search(r"trace idle gaps=(\d+)", part)[1])
                gpu = float(re.search(r"gpu kernel\s+([\d.]+) ms", part)[1])
                tasks.append(
                    (r["ms"][i], seed, i + 1, gpu, gaps, r["den"][i], r["trace"][i])
                )
                base = np.asarray(Image.open(png(d, scene, f"base_{seed}")), int)
                last = np.asarray(Image.open(png(d, scene, f"{name}_{seed}")), int)
                diff = np.abs(last - base)
                files.append(
                    {
                        "scene": scene,
                        "mode": name,
                        "seed": seed,
                        "max_changed_bytes_within_run": r["drift"],
                        "last_vs_baseline_bytes": np.count_nonzero(diff),
                        "max_code_diff": diff.max(),
                        "pixels_over_24": (diff.max(-1) > 24).sum(),
                    }
                )
            total, seed, run, gpu, gaps, den, trace = sorted(tasks)[1]
            budgets.append(
                {
                    "scene": scene,
                    "mode": name,
                    "seed": seed,
                    "warm_run": run,
                    "total_ms": total,
                    "trace_ms": trace,
                    "gpu_ms": gpu,
                    "pause_request_ms": 3 * gaps,
                    "other_trace_ms": trace - gpu - 3 * gaps,
                    "denoiser_ms": den,
                    "other_ms": total - trace - den,
                }
            )
        neo = [
            image(d / scene / f"fast_{seed}" / "linear.f32", 1280, 720).astype(float)
            for seed in pm.seeds
        ]
        cyc = [
            image(d / "cycles" / f"{scene}_{seed}.f32", 1280, 720).astype(float)
            for seed in pm.seeds
        ]
        x, y = np.mean(neo[:2], axis=0), np.mean(cyc[:2], axis=0)
        for which, n, c in [("mean", x, y), ("hold", neo[2], cyc[2])]:
            delta = n - c
            m = c.max(axis=2)
            for region, mask in [
                ("dark", m <= 0.05),
                ("mid", (m > 0.05) & (m <= 1)),
                ("bright", (m > 1) & (m <= 10)),
                ("peak", m > 10),
            ]:
                errors.append(
                    {
                        "scene": scene,
                        "frame": which,
                        "range": region,
                        "pixels": int(mask.sum()),
                        "energy_contribution_pct": 100 * delta[mask].sum() / c.sum(),
                        "squared_error_share_pct": 100
                        * (delta[mask] ** 2).sum()
                        / (delta**2).sum(),
                    }
                )
        top = 166 + 393 * j
        text(40, top + 12, TITLES[scene], 24, MINT, True)
        # Keep the film's aspect ratio and show only the central product.
        for col, frame in enumerate((y, x, 8 * abs(x - y), 8 * abs(neo[2] - cyc[2]))):
            left = 40 + 490 * col
            panel.paste(tile(frame[72:648, 384:896], 288, 324), (left + 76, top + 43))
    text(
        44,
        999,
        "显示使用相同的色调映射，先在线性空间取差和放大。完整画幅参与计分。亮部很亮，差值图仅作定位。",
        22,
        GOLD,
    )
    panel.save(d / "detail.png")
    save(d / "residual.csv", errors)
    save(d / "budget.csv", budgets)
    save(d / "drift.csv", files)
    print((d / "budget.csv").read_text())
    print((d / "residual.csv").read_text())


if __name__ == "__main__":
    diagnostics(Path(sys.argv[1]) / ("round" + sys.argv[2]))
