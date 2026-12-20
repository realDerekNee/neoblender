"""Inspect the same linear-light patches and per-channel conservation on disk."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas
from product_linear import image, tile
from trace_breakdown import SAFE

# Half-open regions, defined on the R70 film before the corrective runs.
ROI = (
    ("镜头", 0, 501, 94, 180, 146, 1.0),
    ("背板", 0, 550, 295, 185, 240, 1.0),
    ("香水亮条", 1, 558, 211, 208, 114, 28.0),
    ("瓶底倒影", 1, 536, 452, 216, 146, 28.0),
)


def rel(x, y):
    return 100 * (x.mean() / y.mean() - 1.0)


def grad(x):
    return np.sqrt(sum((np.diff(x, axis=i) ** 2).sum() for i in (0, 1)))


def metrics(x, y):
    return {
        "energy_pct": rel(x, y),
        "error_pct": 100 * np.sqrt(((x - y) ** 2).sum() / (y**2).sum()),
        "gradient_pct": 100 * grad(x) / grad(y),
        "edge_error_pct": 100 * grad(x - y) / grad(y),
    }


def frames(root, n, scene, m):
    def path(s):
        d = root / f"round{n}"
        return (
            (d / "cycles" / f"{scene}_{s}.f32")
            if m == "cy"
            else d / scene / f"{m}_{s}" / "linear.f32"
        )

    return np.stack([image(path(s), 1280, 720).astype(float) for s in pm.seeds])


def details(root, round_, mode):
    d = root / f"round{round_}"
    raw = []
    rows = []
    panel, _, text = canvas(1824, 1480)
    text(36, 48, "局部对照    /    双种子均值与独立复核", 38, FG, True)
    text(1782, 48, "同一行曝光一致   ·   未做图像对齐", 23, SOFT, False, "rm")
    for x, title in enumerate(
        [
            "Cycles Metal",
            "修复前",
            "修复后",
            "独立种子   /   修复后",
            "独立种子   /   Cycles",
        ]
    ):
        text(38 + 354 * x, 117, title, 23, FG, True)
    for index, scene in enumerate(SAFE):
        source = 74 if index == 0 else 75
        ref = frames(root, 70, scene, "cy")
        before = frames(root, source, scene, "fast")
        after = frames(root, round_, scene, mode)
        if index == 1:
            for run in ["old", "fast"]:
                a = frames(root, 75, scene, run)
                b = frames(root, 77, scene, run)
                for j, s in enumerate(pm.seeds):
                    shifts = 100 * (b[j].sum((0, 1)) / a[j].sum((0, 1)) - 1)
                    raw.append(
                        {
                            "mode": run,
                            "seed": s,
                            **dict(zip("RGB", shifts, strict=True)),
                            "before_gradient": 100 * grad(a[j]) / grad(ref[j]),
                            "after_gradient": 100 * grad(b[j]) / grad(ref[j]),
                            "before_error": metrics(a[j], ref[j])["error_pct"],
                            "after_error": metrics(b[j], ref[j])["error_pct"],
                        }
                    )
        for row, (title, k, x, y, w, h, white) in enumerate(ROI):
            if index != k:
                continue
            roi = np.s_[:, y : y + h, x : x + w]
            r, b, a = (v[roi] for v in [ref, before, after])
            mean, pre, post = (v[:2].mean(0) for v in (r, b, a))
            for label, target, original, final in [
                ("pair", mean, pre, post),
                ("independent", r[2], b[2], a[2]),
            ]:
                for id_, v in [(source, original), (round_, final)]:
                    rows.append(
                        {
                            "scene": scene,
                            "roi": title,
                            "x": x,
                            "y": y,
                            "w": w,
                            "h": h,
                            "round": id_,
                            "frame": label,
                            **metrics(v, target),
                        }
                    )
            top = 164 + 326 * row
            desc = "平均能量" if k == 0 else "线性 NRMSE"
            metric = "energy_pct" if k == 0 else "error_pct"
            q, z = metrics(pre, mean)[metric], metrics(post, mean)[metric]
            text(38, top, f"{title}    {desc}    {q:.2f}%  →  {z:.2f}%", 23, MINT, True)
            text(
                1782,
                top,
                f"第 {source} 轮  →  第 {round_} 轮     ·     线性 RGB ÷ {white:g}",
                21,
                GOLD,
                False,
                "rm",
            )
            scale = min(326 / w, 251 / h)
            tw, th = round(scale * w), round(scale * h)
            for col, v in enumerate((mean, pre, post, a[2], r[2])):
                panel.paste(
                    tile(v / white, tw, th),
                    (38 + 354 * col + (326 - tw) // 2, top + 35 + (251 - th) // 2),
                )
    panel.save(d / "detail.png")
    save(d / "detail.csv", rows)
    save(d / "flux.csv", raw)


if __name__ == "__main__":
    details(Path(sys.argv[1]).resolve(), int(sys.argv[2]), sys.argv[3])
