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
from trace_sparse import SC, SEEDS
from trace_sparse_cpu import WINDOW
from trace_sparse_report import frames, inspect_discard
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


def summary(root):
    # Reproduce the R90 primary averages first, then compare only complete R96 frames.
    cases, _, _ = frames(root, 90)
    ids = cy(root / "round84", 233)[-1][260:406, 24:240]
    assert (
        ids.shape == (146, 216)
        and (ids == 1).sum() == 15363
        and (ids == 5).sum() == 16173
    )
    prior = [
        r
        for r in read(root / "round94/regions.csv")
        if r["scene"] == SC and r["mode"] == "refspan7s96"
    ]
    assert len(prior) == 4
    samples = {
        k: select(v, ids) for k, v in cases.items() if k[1] in ["cy", "refspan7s96"]
    }
    for r in prior:
        a, b = [
            np.mean([samples[s, m][r["region"]] for s in seed_set(79)], 0)
            for m in ("refspan7s96", "cy")
        ]
        delta, err = stat(a, b)
        assert (
            abs(err - float(r["mean_image_nrmse_pct"])) < 1e-7
            and abs(delta - float(r["mean_bias_pct"])) < 1e-7
        )
    d = root / "round96"
    cases, _ = inspect_discard(root)
    films = {k: select(img, ids) for k, img in cases.items()}
    regions = []
    scatter = []
    for (s, m), v in films.items():
        if m == "cy":
            continue
        ref = films[s, "cy"]
        for name, patch in v.items():
            bias, err = stat(patch, ref[name])
            regions.append(
                {
                    "mode": m,
                    "seed": s,
                    "region": name,
                    "pixels": patch.size // 3,
                    "mean": patch.mean(),
                    "reference": ref[name].mean(),
                    "bias_pct": bias,
                    "linear_pct": err,
                }
            )
    save(d / "regions.csv", regions)
    for i, j in itertools.combinations(SEEDS, 2):
        for name, p in films[i, "cy"].items():
            q = films[j, "cy"][name]
            delta = 100 * np.sqrt(
                2 * np.square(p - q).sum() / (np.square(p).sum() + np.square(q).sum())
            )
            scatter.append(
                {"region": name, "left": i, "right": j, "symmetric_pct": delta}
            )
    save(d / "scatter.csv", scatter)
    board, _, text = canvas(1650, 710)
    text(36, 50, "同一台机器、同一组设置    /    Cycles 自身的暗区波动", 36, FG, True)
    text(
        36,
        116,
        "三张已写完的 Metal 参考，128 上限、0.05 自适应、准确预滤。只换种子。",
        23,
        SOFT,
    )
    for k, s in enumerate(SEEDS):
        x = 36 + k * 534
        board.paste(tile(cases[s, "cy"][372:480, 544:736], 512, 288), (x, 160))
        text(
            x,
            496,
            f"种子 {s}    ·    暗区均值 {films[s, 'cy']['暗区'].mean():.5f}",
            24,
            FG,
            True,
        )
        t = [r for r in scatter if r["region"] == "暗区"][k]
        text(
            x,
            570,
            f"{t['left']} 与 {t['right']}    {t['symmetric_pct']:.2f}%",
            26,
            MINT,
            True,
        )
    text(
        36,
        656,
        "每对按两张图的平均平方能量归一，取暗区 4071 个像素。这里的波动不从 Neo 的误差里扣除。",
        22,
        SOFT,
    )
    board.save(d / "scatter.png")


if __name__ == "__main__":
    summary(Path(sys.argv[1]).resolve())
