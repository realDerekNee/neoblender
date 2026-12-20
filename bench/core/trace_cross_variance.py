"""Exact sum-of-squares decomposition on the six archived films per scene."""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from trace_breakdown import SAFE
from trace_edges import ROI, frames
from trace_panels import TITLES


def split(x, y):
    # Do not infer a population variance or project either film into the other.
    assert x.shape == y.shape and x.shape[0] == 3
    a, b = x.mean(0), y.mean(0)
    contributions = np.array(
        [np.mean((a - b) ** 2), np.mean((x - a) ** 2), np.mean((y - b) ** 2)]
    )
    mse = np.mean([np.mean((p - q) ** 2) for p in x for q in y])
    assert mse > 0 and abs(mse - contributions.sum()) < 1e-9 * mse
    shares = 100 * contributions / mse
    scale = np.mean(y * y)
    return {
        "rms_pct": 100 * np.sqrt(mse / scale),
        "mean_image_gap_pct": 100 * np.sqrt(contributions[0] / scale),
        "mean_share": shares[0],
        "neo_share": shares[1],
        "cycles_share": shares[2],
    }


def run(root):
    data = []
    for i, sc in enumerate(SAFE):
        x = frames(root, 77, sc, "mat")
        y = frames(root, 70, sc, "cy")
        data.append({"scene": sc, "region": "整幅", **split(x, y)})
        for label, j, u, v, w, h, _ in ROI:
            if j == i:
                area = np.s_[:, v : v + h, u : u + w]
                data.append({"scene": sc, "region": label, **split(x[area], y[area])})
    panel, draw, txt = canvas(1750, 990)
    txt(42, 55, "误差来自哪里    /    三张图的均值与波动", 38, FG, True)
    colors = ["#8ab4f8", MINT, GOLD]
    for j, label in enumerate(
        ["两边均值图之差", "Neo 种子间波动", "Cycles 种子间波动"]
    ):
        x = 42 + 350 * j
        draw.rectangle((x, 117, x + 23, 140), fill=colors[j])
        txt(x + 39, 129, label, 23, SOFT)
    txt(1695, 130, "均值图差异   /   总误差", 22, SOFT, False, "rm")
    for i, r in enumerate(data):
        y = 224 + 94 * i + (40 if i >= 3 else 0)
        txt(
            42,
            y,
            TITLES[r["scene"]] + "    " + r["region"],
            24,
            FG,
            r["region"] == "整幅",
        )
        x = 332
        for j, key in enumerate(["mean_share", "neo_share", "cycles_share"]):
            n = r[key]
            w = 10 * n
            draw.rectangle((x, y - 26, x + w, y + 26), fill=colors[j])
            txt(x + w / 2, y, f"{n:.1f}%", 18, "#101924", True, "mm")
            x += w
        txt(
            1695,
            y,
            f"{r['mean_image_gap_pct']:.2f}%    /    {r['rms_pct']:.2f}%",
            24,
            FG,
            False,
            "rm",
        )
    txt(
        42,
        862,
        "色条按九种交叉配对的平方误差分解，右列使用同一参考均方根归一化。",
        23,
        SOFT,
    )
    txt(
        42,
        921,
        "均值图仅有三颗种子，仍含随机误差。该分解不能单独证明存在系统性偏差。",
        23,
        SOFT,
    )
    d = root / "round79"
    save(d / "variance.csv", data)
    panel.save(d / "variance.png")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
