"""Read R81 offline. Never score an incomplete scene or infer Metal timing from CPU."""

import sys
from pathlib import Path
from statistics import median

import product_metal as pm
import trace_adaptive as ta
import trace_cycles as tc
import trace_match as tm
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from product_linear import load, tile
from trace_breakdown import SAFE
from trace_edges import ROI, grad
from trace_offline import rgb
from trace_panels import TITLES
from trace_schedule import CAP, FILTERS, MODES, PIXELS

LABELS = {
    "auto": "默认 48",
    "early32": "首次 32",
    "early16": "首次 16",
    "margins": "侧边 8 + 主体 48",
}


def receipt(d, k, mode, ref):
    p = d / "cpu" / k / mode
    r = load(p / "receipt.json")
    assert k == f"{r['scene']}_{r['seed']}" and mode == r["mode"]
    assert r["input"] == ref["cases"][k]["sha256"]
    hist = {int(n): c for n, c in r["counts"].items()}
    assert all(isinstance(n, int) and n > 0 for n in hist.values())
    assert min(hist) >= 8 and max(hist) <= CAP and sum(hist.values()) == PIXELS
    assert all(n % 16 == 0 or (mode == "margins" and n == 8) for n in hist)
    if mode == "margins":
        assert not ({16, 32} & set(hist))
    assert sum(n * c for n, c in hist.items()) / PIXELS == r["avg_spp"]
    assert tuple(r["outputs"]) == FILTERS and r["cpu_trace_ms"] > 0
    for arm, t in r["outputs"].items():
        assert (
            t["filter_ms"] > 0
            and 0 < t["width"] <= 1280
            and pm.digest(p / (arm + ".f32")) == t["sha256"]
        )
    return r


def score(root, a):
    d = root / "round81"
    ref = ta.config(root)
    cy = root / "round70/cycles"
    tc.verify(cy, ref)
    spec = load(d / "cpu/plan.json")
    assert spec["backend"] == "cpu" and spec["cap"] == CAP and spec["reference"] == 70
    assert (
        spec["modes"] == MODES
        and tuple(spec["seeds"]) == pm.seeds
        and tuple(spec["scenes"]) == SAFE
    )
    assert tuple(spec["filters"]) == FILTERS
    rows, seeds, hist = [], [], []
    for sc in SAFE:
        keys = [f"{sc}_{z}" for z in pm.seeds]
        targets = {k: rgb(cy / (k + ".f32")) for k in keys}
        for m in MODES:
            receipts = {k: receipt(d, k, m, ref) for k in keys}
            for r in receipts.values():
                hist.append(
                    {
                        "scene": sc,
                        "mode": m,
                        "seed": r["seed"],
                        "spp": r["avg_spp"],
                        "trace_ms": r["cpu_trace_ms"],
                        **{
                            f"n{n}": r["counts"].get(str(n), 0)
                            for n in (8, *range(16, CAP + 1, 16))
                        },
                    }
                )
            spp = median(t["avg_spp"] for t in receipts.values())
            if m == "auto":
                base = spp
            for arm in FILTERS:
                outs = {}
                batch = []
                for k, rec in receipts.items():
                    f = d / "cpu" / k / m / (arm + ".f32")
                    out = outs[k] = rgb(f)
                    target = targets[k]
                    b, e = a.meanerr(out, target), a.nrmse(out, target)
                    meta = rec["outputs"][arm]
                    row = {
                        "scene": sc,
                        "mode": m,
                        "filter": arm,
                        "seed": rec["seed"],
                        "avg_spp": rec["avg_spp"],
                        "trace_ms": rec["cpu_trace_ms"],
                        "filter_ms": meta["filter_ms"],
                        "width": meta["width"],
                        "bias_pct": b,
                        "nrmse_pct": e,
                        "within_limits": abs(b) <= 2 and e <= 6,
                        "gradient_ratio": grad(out) / grad(target),
                        "reference": pm.digest(cy / (k + ".f32")),
                        "output": meta["sha256"],
                    }
                    batch.append(row)
                    seeds.append(row)
                ind = a.compare_pair(
                    "physics", sc, ref["cases"], outs, targets, outs, targets
                )
                passes = sum(bool(t["within_limits"]) for t in batch)
                active = all(t["width"] < 1280 for t in batch)
                qualified = bool(
                    ind["passed"] and ind["spatial_passed"] and passes == 3 and active
                )
                rows.append(
                    {
                        "scene": sc,
                        "mode": m,
                        "filter": arm,
                        "spp": spp,
                        "saved_pct": 100 * (1 - spp / base),
                        "trace_ms": median(t["trace_ms"] for t in batch),
                        "filter_ms": median(t["filter_ms"] for t in batch),
                        "bias_pct": ind["delta_pct"],
                        "nrmse_pct": ind["nrmse_pct"],
                        "hold_bias_pct": batch[-1]["bias_pct"],
                        "hold_nrmse_pct": batch[-1]["nrmse_pct"],
                        "worst_pct": max(t["nrmse_pct"] for t in batch),
                        "passes": passes,
                        "packed_all": active,
                        "within_cpu_only": qualified,
                        "metal_ms": None,
                        "speedup": None,
                    }
                )
    assert len(seeds) == 48 and len(rows) == 16 and len(hist) == 24
    save(d / "seed.csv", seeds)
    save(d / "speed.csv", rows)
    save(d / "stops.csv", hist)
    return rows


def pictures(root, rows):
    d = root / "round81"
    panel, _, txt = canvas(1880, 1290)
    txt(38, 51, "提前停采    /    画质能保留多少", 38, FG, True)
    txt(
        1840,
        51,
        "独立种子 365    ·    仅预滤反照率    ·    CPU 对照",
        23,
        SOFT,
        False,
        "rm",
    )
    txt(
        38,
        105,
        "局部分别为镜头和瓶底反射。数字为全幅线性误差及三颗种子的中位采样量。",
        22,
        SOFT,
    )
    for i, sc in enumerate(SAFE):
        top = 157 + 555 * i
        k = f"{sc}_{pm.seeds[-1]}"
        for j, m in enumerate(["cycles", *MODES]):
            x = 38 + j * 365
            if m == "cycles":
                f = rgb(root / f"round70/cycles/{k}.f32")
                title = "Cycles  存档"
                caption = TITLES[sc] + "    /    参考"
                color = SOFT
            else:
                f = rgb(d / "cpu" / k / m / "albedo.f32")
                r = next(
                    t
                    for t in rows
                    if (t["scene"], t["mode"], t["filter"]) == (sc, m, "albedo")
                )
                title = LABELS[m]
                caption = f"{r['hold_nrmse_pct']:.2f}%    ·    {r['spp']:.2f} spp"
                color = MINT if r["within_cpu_only"] else GOLD
            txt(x, top, title, 24, FG, True)
            panel.paste(tile(f, 336, 189), (x, top + 36))
            _, _, u, v, w, h, scale = ROI[(0, 3)[i]]
            crop = f[v : v + h, u : u + w] / scale
            if i == 0:
                crop = crop[15:132]
            panel.paste(tile(crop, 336, round(336 * crop.shape[0] / w)), (x, top + 238))
            txt(x, top + 504, caption, 23, color)
    panel.save(d / "compare.png")
    panel, draw, txt = canvas(1830, 1160)
    txt(40, 54, "采样量与最差种子    /    128 spp 上限", 38, FG, True)
    txt(1790, 54, "CPU    ·    柱长为平均采样量，非时间", 22, SOFT, False, "rm")
    for i, sc in enumerate(SAFE):
        top = 133 + i * 494
        txt(40, top, TITLES[sc], 27, FG, True)
        for x, label in [
            (345, "采样量"),
            (1080, "节省样本"),
            (1340, "双预滤最差误差"),
            (1600, "仅反照率最差误差"),
        ]:
            txt(x, top, label, 21, SOFT)
        for j, m in enumerate(MODES):
            y = top + 83 + 99 * j
            group = [r for r in rows if r["scene"] == sc and r["mode"] == m]
            assert [r["filter"] for r in group] == list(FILTERS)
            t = group[0]
            txt(40, y, LABELS[m], 24, FG)
            draw.rounded_rectangle((345, y - 16, 925, y + 16), 4, fill=PANEL)
            draw.rounded_rectangle(
                (345, y - 16, 345 + round(580 * t["spp"] / 64), y + 16),
                4,
                fill="#87adf7",
            )
            txt(1020, y, f"{t['spp']:.2f}", 24, FG, False, "rm")
            txt(1090, y, f"{t['saved_pct']:.1f}%", 24, FG)
            for r, x in zip(group, (1340, 1600), strict=True):
                txt(
                    x,
                    y,
                    f"{r['worst_pct']:.3f}%",
                    25,
                    MINT if r["within_cpu_only"] else GOLD,
                    True,
                )
    txt(
        40,
        1110,
        "绿色表示双种子均值和三颗单独种子均通过。橙色表示至少一项未过。未测 Metal。",
        22,
        SOFT,
    )
    panel.save(d / "samples.png")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(tm.timed.AUDIT))
    import accept as a

    pictures(root, score(root, a))
