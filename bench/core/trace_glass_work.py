"""Separate path counts from wall time, and show per-seed spread. CPU-only reduction."""

import sys
from pathlib import Path

import numpy as np
from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas, read
from product_linear import image
from trace_amber_reference import blocks
from trace_closeup import stat
from trace_flux import refs
from trace_sparse_cpu import WINDOW


def costs(d, truth):
    data = read(d / "seed.csv")
    full = read(d / "cross_full.csv")
    pay = {r["mode"]: r["qualified"] == "True" for r in read(d / "speed.csv")}
    cells = []
    phases = []
    primary = 1280 * 720
    for r in data:
        m, s = r["mode"], r["seed"]
        p = d / "perfume_glass" / f"{m}_{s}" / "linear.f32"
        target = image(p, 1280, 720)[WINDOW].astype(float)
        dark = [stat(target, x)[0] for x in truth]
        bx = max(abs(x) for x in dark)
        ms = float(r["ms"])
        cy = float(r["cy_ms"])
        n = primary
        prev = 0
        paths = 0
        checks = [tuple(map(int, t.split(":"))) for t in r["checks"].split()]
        for end, size in [*checks, (int(r["spp"]), 0)]:
            assert 0 <= size <= n and prev < end
            phases.append(
                {
                    "mode": m,
                    "seed": s,
                    "from": prev,
                    "to": end,
                    "count": n,
                    "paths": n * (end - prev),
                }
            )
            paths += n * (end - prev)
            n, prev = size, end
        assert abs(float(r["avg_spp"]) - paths / primary) < 1.0e-8
        cells.append(
            {
                "mode": m,
                "seed": s,
                "ms": ms,
                "cy_ms": cy,
                "paths": paths,
                "dark_max": bx,
                "dark_blocks": stat(blocks(target), blocks(truth.mean(0)))[1],
                "roi_nrmse": stat(target, truth.mean(0))[1],
            }
        )
    for m in pay:
        cross = [r for r in full if r["mode"] == m]
        assert len(cross) == 9
        pay[m] &= all(
            abs(float(x["bias"])) <= 2 and float(x["nrmse"]) <= 6 for x in cross
        ) and all(r["dark_max"] <= 2 for r in cells if r["mode"] == m)
    for row in cells:
        row["qualified"] = pay[row["mode"]]
        row["speed"] = row["cy_ms"] / row["ms"] if row["qualified"] else ""
    if d.name == "round140":
        for cell in cells:
            cell.update(cycles_source=128, historical_ratio=cell["speed"], speed="")
    save(d / "phases.csv", phases)
    save(d / "paired_cost.csv", cells)
    return cells, phases


def draw(root, n):
    d = root / f"round{n}"
    truth = refs(root)
    data, phases = costs(d, truth)
    # Keep the earlier allocation separate from the current price panel.
    earlier = read(root / "round122/seed.csv")
    modes = list(dict.fromkeys(r["mode"] for r in data))
    seeds = list(dict.fromkeys(r["seed"] for r in data))
    assert len(modes) == len(seeds) == 3
    pic, dr, text = canvas(1660, 1050)
    text(38, 54, "香水    /    三颗种子的整帧时间", 37, FG, True)
    text(1620, 54, f"第 {n} 轮   ·   各取三次中位   ·   毫秒", 24, SOFT, anchor="rm")
    scale = 1025 / max(max(r["ms"], r["cy_ms"]) for r in data)
    for idx, s in enumerate(seeds):
        top = 130 + 193 * idx
        samples = [v for v in data if v["seed"] == s]
        assert len(samples) == 3
        ref = samples[0]["cy_ms"]
        text(39, top + 58, s, 26, FG, True)
        for j, name in enumerate(["Cycles 历史" if n == 140 else "Cycles", *modes]):
            r = next((v for v in samples if v["mode"] == name), None)
            t = r["ms"] if r else ref
            y = top + 40 * j
            text(176, y, name, 22, FG)
            dr.rounded_rectangle(
                (369, y - 10, 369 + t * scale, y + 10),
                5,
                fill=SOFT if not j else MINT if t <= ref else GOLD,
            )
            note = (
                ""
                if not r or n == 140
                else f"   {r['speed']:.2f}×"
                if r["qualified"]
                else "   未过线"
            )
            text(387 + t * scale, y, f"{t:.1f}" + note, 21, FG)
    dr.line((38, 706, 1620, 706), fill=PANEL, width=3)
    text(38, 755, "每帧发射的相机路径    /    三颗平均", 28, FG, True)
    text(
        1620,
        755,
        "前 8 样本   +   补采   =   总计，单位为百万条",
        21,
        SOFT,
        anchor="rm",
    )
    baseline = [r for r in earlier if r["mode"] == "refWalk14"]
    active4 = [int(r["checks"].split()[0].split(":")[1]) for r in baseline]
    first = 4 * (1280 * 720 + np.mean(active4))
    total = np.mean([float(r["avg_spp"]) * 1280 * 720 for r in baseline])
    assert len(baseline) == 3 and all(r["checks"].startswith("4:") for r in baseline)
    for j, name in enumerate(["122 · Walk14", *modes]):
        if not j:
            a, b = first, total - first
        else:
            a = (
                sum(r["paths"] for r in phases if r["mode"] == name and r["to"] <= 8)
                / 3
            )
            b = (
                sum(r["paths"] for r in phases if r["mode"] == name and r["from"] >= 8)
                / 3
            )
        y = 817 + 51 * j
        text(38, y, name, 21, FG)
        dr.rectangle((290, y - 12, 290 + a * 900 / total, y + 12), fill=MINT)
        dr.rectangle(
            (290 + a * 900 / total, y - 12, 290 + (a + b) * 900 / total, y + 12),
            fill=SOFT,
        )
        text(
            1604,
            y,
            f"{a / 1e6:.3f}    +    {b / 1e6:.3f}    =    {(a + b) / 1e6:.3f}",
            22,
            FG,
            anchor="rm",
        )
        print(
            name,
            round(a),
            round(b),
            round((a + b) / total, 5),
            [
                round(r["speed"], 3) if r["speed"] else None
                for r in data
                if r["mode"] == name
            ],
        )
    pic.save(d / "work.png")


if __name__ == "__main__":
    draw(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
