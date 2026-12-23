"""Frozen crops and all nine seed pairings, separate from the qualification gate."""

import sys
from pathlib import Path

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, SOFT, canvas, read
from product_linear import image, tile
from trace_breakdown import SAFE
from trace_edges import ROI
from trace_products import seed_set
from trace_split_report import cy


def stat(a, b):
    return (
        100 * (a.mean() / b.mean() - 1),
        100 * np.sqrt(np.square(a - b).mean() / np.square(b).mean()),
    )


def small(a, b):
    bias, err = stat(a.mean(axis=0), b.mean(axis=0))
    return {
        "pixels": a[0].size // 3,
        "mean_bias_pct": bias,
        "mean_image_nrmse_pct": err,
        "share_pct": 100 * np.square((a - b).mean(0)).mean() / np.square(a - b).mean(),
        "worst_pct": max(stat(p, q)[1] for p, q in zip(a, b, strict=True)),
    }


def run(root, dest, choices, n=90):
    assert n in (88, 90)
    seeds = seed_set(79) if n == 90 else pm.seeds
    d = root / f"round{n}"
    cy_dir = d / "cycles" if n == 90 else root / "round70/cycles"
    known = {(x["scene"], x["mode"], int(x["seed"])): x for x in read(d / "seed.csv")}
    ids = cy(root / "round84", 233)[-1][260:406, 24:240]
    assert ids.shape == (146, 216) and ((ids == 1) | (ids == 5)).all()
    board, draw, txt = canvas(1770, 1570)
    txt(40, 55, "固定裁片    /    三颗种子均值与末颗单张", 38, FG, True)
    txt(1726, 55, "同一行曝光一致   ·   原始坐标   ·   线性 RGB", 21, MINT, False, "rm")
    for i, title in enumerate(
        [
            "Cycles 均值",
            "产品 8 均值",
            "同深度 12 均值",
            f"Cycles   /   {seeds[2]}",
            f"同深度 12   /   {seeds[2]}",
        ]
    ):
        txt(40 + 343 * i, 120, title, 23, FG, True)
    crops = []
    pairs = []
    for idx, sc in enumerate(SAFE):
        ref = np.stack(
            [image(cy_dir / f"{sc}_{s}.f32", 1280, 720) for s in seeds]
        ).astype(float)
        samples = {}
        for item in choices:
            if item["scene"] != sc:
                continue
            mode = item["mode"]
            data = []
            for sn in seeds:
                path = d / sc / f"{mode}_{sn}" / "linear.f32"
                assert pm.digest(path) == known[sc, mode, sn]["hash"]
                data.append(image(path, 1280, 720))
            arr = np.stack(data).astype(float)
            for i, p in enumerate(arr):
                for j, q in enumerate(ref):
                    bias, err = stat(p, q)
                    if i == j:
                        assert (
                            abs(float(known[sc, mode, seeds[i]]["raw_pct"]) - err)
                            < 1e-5
                        )
                    pairs.append(
                        {
                            "scene": sc,
                            "mode": mode,
                            "glossy": item["glossy"],
                            "role": item["role"],
                            "neo_seed": seeds[i],
                            "cy_seed": seeds[j],
                            "bias_pct": bias,
                            "nrmse_pct": err,
                            "within": abs(bias) <= 2 and err <= 6,
                        }
                    )
            if item["role"] == "primary":
                samples[int(item["glossy"])] = arr
            for name, k, x, y, w, h, gain in ROI:
                if k != idx:
                    continue
                tag = "瓶底框" if name == "瓶底倒影" else name
                a = arr[:, y : y + h, x : x + w]
                b = ref[:, y : y + h, x : x + w]
                r = {
                    "scene": sc,
                    "mode": mode,
                    "role": item["role"],
                    "glossy": item["glossy"],
                }
                crops.append(dict(**r, region=tag, **small(a, b)))
                if tag == "瓶底框":
                    assert (x, y, w, h) == (536, 452, 216, 146)
                    for label, code in [("直视瓶身", 1), ("台面倒影", 5)]:
                        crops.append(
                            dict(
                                **r,
                                region=label,
                                **small(a[:, ids == code], b[:, ids == code]),
                            )
                        )
        assert sorted(samples) == [8, 12]
        for row, (name, k, x, y, w, h, gain) in enumerate(ROI):
            if k != idx:
                continue
            tag = "瓶底框" if name == "瓶底倒影" else name
            t = 168 + 335 * row
            draw.line((40, t - 20, 1720, t - 20), fill="#334457")
            txt(
                40,
                t,
                f"{tag}    ·    {w} × {h}    ·    线性值除以 {gain:g}",
                22,
                FG,
                True,
            )
            results = sorted(
                [r for r in crops if r["region"] == tag and r["role"] == "primary"],
                key=lambda r: int(r["glossy"]),
            )
            assert len(results) == 2
            for x0, v in zip([650, 1200], results, strict=True):
                txt(
                    x0,
                    t,
                    f"{v['glossy']} 次    能量 {v['mean_bias_pct']:+.2f}%    线性 {v['mean_image_nrmse_pct']:.2f}%",
                    22,
                    GOLD
                    if abs(v["mean_bias_pct"]) > 2 or v["mean_image_nrmse_pct"] > 6
                    else MINT,
                )
            rect = np.s_[:, y : y + h, x : x + w]
            c, p, s = ref[rect], samples[8][rect], samples[12][rect]
            sf = min(326 / w, 261 / h)
            u, v = round(w * sf), round(h * sf)
            for j, z in enumerate([c.mean(0), p.mean(0), s.mean(0), c[-1], s[-1]]):
                board.paste(
                    tile(z / gain, u, v),
                    (40 + 343 * j + (326 - u) // 2, t + 30 + (261 - v) // 2),
                )
        del samples, ref, arr
    txt(
        40,
        1520,
        "数值取三张均值图对相应 Cycles 均值图的差。黄色为局部超线。整帧单张验收另计。",
        22,
        SOFT,
    )
    board.save(dest / "details.png")
    save(dest / "regions.csv", crops)
    save(dest / "cross.csv", pairs)
    for r in choices:
        q = [x for x in pairs if x["scene"] == r["scene"] and x["mode"] == r["mode"]]
        assert len(q) == 9
        print(
            r["scene"],
            r["mode"],
            sum(x["within"] for x in q),
            round(max(x["nrmse_pct"] for x in q), 4),
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["88"]:
        from trace_holdout import plan

        run(root, root / "round88", plan(root, (88,))["selection"], 88)
    else:
        assert not sys.argv[2:]
        run(root, root / "round94", read(root / "round90/selection.csv"))
