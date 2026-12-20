"""Offline diagnostics. Never subtract independent seed scatter or alter qualification."""

import itertools
import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, MINT, SOFT, canvas, read
from product_linear import tile
from trace_closeup import stat
from trace_edges import ROI
from trace_products import seed_set
from trace_sparse import ARMS, SC, SEEDS
from trace_sparse_cpu import WINDOW
from trace_sparse_report import frames
from trace_split_report import cy


def select(a, ids):
    assert a.shape == (720, 1280, 3) and np.isfinite(a).all()
    out = {"暗区": a[WINDOW]}
    for name, idx, x, y, w, h, _ in ROI:
        if idx == 1:
            patch = a[y : y + h, x : x + w]
            if name == "瓶底倒影":
                assert (x, y, w, h) == (536, 452, 216, 146)
                out["瓶底框"] = patch
                out["直视瓶身"] = patch[ids == 1]
                out["台面倒影"] = patch[ids == 5]
            else:
                out[name] = patch
    return {name: x.astype(np.float64) for name, x in out.items()}


def summary(root, n):
    cases, _, _ = frames(root, n)
    seeds = SEEDS if n == 96 else seed_set(79)
    ids = cy(root / "round84", 233)[-1][260:406, 24:240]
    assert (
        ids.shape == (146, 216)
        and (ids == 1).sum() == 15363
        and (ids == 5).sum() == 16173
    )
    d = root / f"round{n}"
    modes = [m[0] for m in ARMS] if n == 96 else ["refspan7s96"]
    samples = {(s, m): select(cases[s, m], ids) for s in seeds for m in ["cy", *modes]}
    rows = []
    pairs = []
    for name in samples[seeds[0], "cy"]:
        refs = [samples[s, "cy"][name] for s in seeds]
        for mode in ["cy", *modes]:
            films = [samples[s, mode][name] for s in seeds]
            for i, j in itertools.combinations(range(len(seeds)), 2):
                p, q = films[i], films[j]
                # A single symmetric denominator makes the three pairings order independent.
                delta = 100 * np.sqrt(
                    (2 * np.square(p - q)).sum()
                    / (np.square(p).sum() + np.square(q).sum())
                )
                pairs.append(
                    {
                        "mode": mode,
                        "region": name,
                        "left": seeds[i],
                        "right": seeds[j],
                        "symmetric_pct": delta,
                    }
                )
            a, b = np.mean(films, axis=0), np.mean(refs, axis=0)
            bias, nrmse = stat(a, b)
            v = [
                r["symmetric_pct"]
                for r in pairs
                if r["mode"] == mode and r["region"] == name
            ]
            assert len(v) == 3
            rows.append(
                {
                    "mode": mode,
                    "region": name,
                    "pixels": a.size // 3,
                    "mean": a.mean(),
                    "bias_pct": bias,
                    "linear_pct": nrmse,
                    "within_min_pct": min(v),
                    "within_median_pct": np.median(v),
                    "within_max_pct": max(v),
                }
            )
    if n == 90:
        # Reproduce the original region numbers from the same samples as a cross-check.
        previous = {
            r["region"]: r
            for r in read(root / "round94/regions.csv")
            if r["scene"] == SC and r["mode"] == modes[0]
        }
        assert len(previous) == 4
        for r in rows:
            if r["mode"] == modes[0] and r["region"] in previous:
                s = previous[r["region"]]
                assert (
                    r["pixels"] == int(s["pixels"])
                    and abs(r["linear_pct"] - float(s["mean_image_nrmse_pct"])) < 1e-7
                    and abs(r["bias_pct"] - float(s["mean_bias_pct"])) < 1e-7
                )
        return
    save(d / "regions.csv", rows)
    save(d / "scatter.csv", pairs)
    data = {(r["mode"], r["region"]): r for r in rows}
    panel, _, text = canvas(1700, 1155)
    text(35, 54, "从瓶身到倒影    /    三种子均值图", 38, FG, True)
    text(1665, 54, "同一曝光   ·   先平均线性 RGB 再显示", 23, MINT, False, "rm")
    for j, (m, label) in enumerate(
        zip(
            ["cy", "ref8", "ref48", "ref96"],
            [
                "Cycles    /    128",
                "Neo    /    下限 8",
                "Neo    /    下限 48",
                "Neo    /    下限 96",
            ],
            strict=True,
        )
    ):
        x = 34 + 414 * j
        text(x, 129, label, 26, FG, True)
        mid = np.mean(
            [cases[s, m][192:608, 512:768].astype(float) for s in seeds], axis=0
        )
        panel.paste(tile(mid, 384, 624), (x, 170))
        for k, name in enumerate(("香水亮条", "暗区", "直视瓶身", "台面倒影")):
            r = data[m, name]
            word = (
                f"{name}   {r['linear_pct']:.2f}%"
                if j
                else f"{name}    {r['pixels']:,} 像素"
            )
            text(x, 842 + 49 * k, word, 23, MINT if k == 1 else FG, k == 1)
    text(
        35,
        1061,
        "后三列均为光泽深度 12、上限 96，数字为各区域对第一列的线性 NRMSE。瓶底框按首个命中物体拆分。",
        22,
        SOFT,
    )
    text(
        35,
        1110,
        "这组均值图用于定位偏差。验收和计时仍以每颗单独的成片及 R6 双种子判据为准。",
        22,
        SOFT,
    )
    panel.save(d / "regions.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    summary(root, 90)
    summary(root, 96)
