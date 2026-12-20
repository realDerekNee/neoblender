"""Roll up complete, authorized batches. Do not rank incomplete or unmatched points."""

import csv
import sys
from pathlib import Path
from statistics import median

from paired_pacing import save
from physics_r2_report import FG, GOLD, MINT, PANEL, SOFT, canvas
from product_linear import load
from trace_breakdown import SAFE
from trace_panels import TITLES
from trace_products import seed_set, settings

PARTS = ("trace_ms", "denoise_ms", "other_ms")
LIMITS = {SAFE[0]: (78, 28, 11), SAFE[1]: (92, 32, 12)}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def parse(root, n):
    d = root / f"round{n}"
    _, arms = settings(n)
    summary = read(d / "speed.csv")
    detail = read(d / "seed.csv")
    counters = read(d / "counters.csv")
    assert sum(int(t["n"]) for t in counters) == sum(
        j["runs"] for j in load(d / "batch.json")["jobs"]
    )
    assert all(
        all(int(t[k]) == 0 for k in ("traversal", "shadow", "bounce")) for t in counters
    )
    assert len(summary) == 2 * len(arms)
    rows = {}
    for r in summary:
        sc, arm = r["scene"], r["mode"]
        assert sc in SAFE and arm in arms and (sc, arm) not in rows
        seeds = [t for t in detail if (t["scene"], t["mode"]) == (sc, arm)]
        assert tuple(int(t["seed"]) for t in seeds) == seed_set(n)
        duration = float(r["ms"])
        assert duration == median(float(t["ms"]) for t in seeds)
        assert abs(duration - sum(float(r[k]) for k in PARTS)) < 1e-5
        pair = (
            abs(float(r["bias_pct"])) <= 2
            and float(r["spatial_pct"]) <= 6
            and float(r["clip_pp"]) <= 1
        )
        single = [
            abs(float(t["bias_pct"])) <= 2 and float(t["raw_pct"]) <= 6 for t in seeds
        ]
        stable = all(
            int(t["drift"]) == 0 and t["same_schedule"] == "True" for t in seeds
        )
        eligible = stable and pair and single[2]
        if n == 79:
            eligible = eligible and all(single)
        assert eligible == (r["qualified"] == "True")
        assert bool(r["speedup"]) == (eligible and r["same_filter"] == "True")
        assert bool(r["alternative_ratio"]) == (
            eligible and r["same_filter"] == "False"
        )
        if eligible:
            assert (
                abs(
                    float(r["speedup"] or r["alternative_ratio"]) * duration
                    - float(r["cycles_ms"])
                )
                < 1e-5
            )
        rows[sc, arm] = {
            "round": n,
            **r,
            "single_passes": sum(single),
            "stable": stable,
            "edge_ratio_pct": 100 * median(float(q["gradient_ratio"]) for q in seeds),
            "edge_error_pct": 100 * median(float(q["gradient_error"]) for q in seeds),
            "budget_ms": sum(LIMITS[sc]),
            "budget_factor": duration / sum(LIMITS[sc]),
        }
    return rows


def summary(root, last, choices):
    out = root / f"round{last}"
    requested = sorted({n for group in choices for _, n, _ in group})
    # A failed receipt must not be decoded as a completed benchmark.
    for n in requested:
        d = root / f"round{n}"
        assert (d / "lease.json").exists() and not (d / "discard.json").exists()
    tables = {n: parse(root, n) for n in requested}
    all_rows = [r for table in tables.values() for r in table.values()]
    save(out / "ledger.csv", all_rows)
    panel, draw, txt = canvas(1740, 1170)
    txt(42, 52, "10 倍整帧预算    /    实际还差多少", 40, FG, True)
    txt(1698, 52, "720p   ·   热帧中位数   ·   毫秒", 22, SOFT, False, "rm")
    colors = ["#87adf7", MINT, GOLD]
    for j, label in enumerate(["追踪及辅助图", "降噪及重建", "其他"]):
        x = 43 + j * 270
        draw.rounded_rectangle((x, 104, x + 23, 127), 4, fill=colors[j])
        txt(x + 38, 116, label, 22, SOFT)
    txt(1698, 116, "下方色条按实际耗时绘制，虚线为 10 倍门槛", 20, SOFT, False, "rm")
    selected = []
    for i, sc in enumerate(SAFE):
        y = 185 + 480 * i
        rows = [(label, tables[n][sc, arm]) for label, n, arm in choices[i]]
        assert len(rows) == 4
        base = float(rows[0][1]["cycles_ms"])
        txt(42, y, f"{TITLES[sc]}    ·    Cycles {base:.1f} ms", 28, FG, True)
        txt(1698, y, "追踪   +   降噪   +   其他    /    整帧", 21, SOFT, False, "rm")
        totals = [float(r["ms"]) for _, r in rows]
        width = 810 / max(totals)
        groups = [("10 倍预算", LIMITS[sc], None)]
        for label, r in rows:
            selected.append({"label": label, **r})
            groups.append((label, [float(r[k]) for k in PARTS], r))
        for j, (label, parts, r) in enumerate(groups):
            line = y + 70 + j * 78
            txt(42, line, label, 24, FG, j == 0)
            left = 350.0
            draw.rectangle((left, line - 14, left + 810, line + 14), fill=PANEL)
            for q, s in enumerate(parts):
                right = left + width * s
                if s > 0:
                    draw.rectangle(
                        (round(left), line - 14, round(right), line + 14),
                        fill=colors[q],
                    )
                left = right
            txt(
                1698,
                line - 10,
                "  +  ".join(f"{s:.1f}" for s in parts) + f"    /    {sum(parts):.1f}",
                23,
                FG,
                False,
                "rm",
            )
            if r is not None:
                quality = r["qualified"] == "True"
                result = (
                    "同设置通过"
                    if r["speedup"]
                    else "替代配置通过"
                    if quality
                    else "未过线"
                )
                txt(
                    1698,
                    line + 19,
                    f"{result}   ·   独立误差 {float(r['third_pct']):.2f}%   ·   预算的 {float(r['budget_factor']):.2f} 倍",
                    18,
                    MINT if quality else GOLD,
                    False,
                    "rm",
                )
        threshold = 350 + width * sum(LIMITS[sc])
        for yy in range(y + 39, y + 411, 12):
            draw.line((threshold, yy, threshold, yy + 6), fill=FG, width=2)
    panel.save(out / "budget.png")
    save(out / "budget.csv", selected)
    for r in selected:
        print(
            r["scene"],
            r["round"],
            r["mode"],
            round(float(r["ms"]), 1),
            r["single_passes"],
            r["qualified"],
        )


if __name__ == "__main__":
    summary(
        Path(sys.argv[1]).resolve(),
        77,
        [
            [
                ("原路径", 77, "old"),
                ("新内核", 77, "fast"),
                ("材质特化", 77, "mat"),
                ("停采和快档", 77, "pilot"),
            ]
            for _ in SAFE
        ],
    )
