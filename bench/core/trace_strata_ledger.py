"""Reconcile measured 720p frames with frozen Cycles, including the pre-existing qualification."""

import re
import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
from paired_pacing import save
from physics_r2_report import read
from product_linear import load
from trace_breakdown import dump
from trace_closeup import stat
from trace_detail_gate import SCENE, SEEDS, cameras, image
from trace_product_report import qualify
from trace_stable import baseline


def receipt(row, folder):
    a = load(folder / "actual.json")
    assert a["device"] == "metal" and not any(a["limits"]) and not a["drift"]
    assert pm.digest(folder / "linear.f32") == a["linear_hash"]
    frames = (folder / "gpu.log").read_text().split("hb: metal wf")[1:]
    assert len(frames) == 4
    assert (folder / "gpu.log").read_text().count("glass walk steps=4 depth=12") == 4
    measurements = []
    seq = []
    for i, f in enumerate(frames):
        assert "ray limits traversal=0 shadow=0 bounce=0" in f
        assert "batch 1, adapt 0.375" in f
        captures = re.findall(r"nb: active (\d+)/921600 after (\d+)", f)
        seq.append(captures)
        paths = prev = 0
        active = 921600
        for live, stop in [*captures, (0, 96)]:
            paths += active * (int(stop) - prev)
            assert prev < int(stop) <= 96
            active = int(live)
            prev = int(stop)
        cmd, cap, maximum, peak = re.search(
            r"trace tiles=(\d+) path_cap=(\d+) final_cap=\d+ max_paths=(\d+) max_ms=([\d.]+)",
            f,
        ).groups()
        assert int(maximum) <= int(cap) <= 8192 and captures
        if not i:
            continue
        ms, trace, den = [a[k][i - 1] for k in ("ms", "trace", "den")]
        measurements.append(
            {
                "mode": row["mode"],
                "seed": int(row["seed"]),
                "hot": i,
                "ms": ms,
                "trace": trace,
                "gpu": float(re.search(r"gpu kernel\s+([\d.]+) ms", f)[1]),
                "idle": float(re.search(r"submit overlap=.* idle=([\d.]+)", f)[1]),
                "den": den,
                "detail": float(
                    re.search(r"glass detail direct=\d+ reflected=\d+ ([\d.]+) ms", f)[
                        1
                    ]
                ),
                "other": ms - trace - den,
                "avg_spp": paths / 921600,
                "tiles": int(cmd),
                "max_paths": int(maximum),
                "max_ms": float(peak),
                "linear": a["linear_hash"],
                "raw": pm.digest(folder / "linear.raw"),
            }
        )
    assert all(x == seq[0] for x in seq)
    return measurements


def ledger(root, n):
    d = root / f"round{n}"
    spec = load(d / "batch.json")
    c = baseline(root, 140)["cycles_baseline"]
    assert c == load(root / "round140/batch.json")["cycles_baseline"]
    dump(d / "historical.json", c)
    times = load(root / "round128/cycles/actual.json")
    right = {f"{SCENE}_{s}": x.astype(float) for s, x in cameras(root).items()}
    hist = median(median(x["ms"]) for x in times.values())
    rows = read(d / "detail.csv")
    summary = []
    frames = []
    pair = []
    moved = []
    from trace_gate import TOOL

    sys.path.insert(0, str(TOOL))
    import accept as audit

    for mode in sorted({r["mode"] for r in rows if r["mode"] != "refT32"}):
        left = {}
        stats = []
        hot = []
        all_ok = True
        for s in SEEDS:
            rec = next(r for r in rows if r["mode"] == mode and int(r["seed"]) == s)
            all_ok &= rec["ok"] == "True" and int(rec["gaps"]) == 0
            folder = d / SCENE / f"{mode}_{s}"
            j = load(folder / "plan.json")
            assert spec["sha"] == j["sha256"] and spec["input"] == j["input"]
            a = receipt(rec, folder)
            frames.extend(a)
            m = sorted(a, key=lambda x: x["ms"])[1]
            hot.append(m)
            key = f"{SCENE}_{s}"
            left[key] = image(folder / "linear.f32").astype(float)
            bias, err = stat(left[key], right[key])
            stats.append(
                {
                    "seed": s,
                    "raw_pct": err,
                    "bias_pct": bias,
                    "drift": 0,
                    "same_schedule": True,
                }
            )
            if n == 159:
                old = root / "round152" / SCENE / f"{mode}_{s}"
                prior = image(old / "linear.f32")
                dif = np.any(left[key] != prior, axis=2)
                y, x = np.where(dif)
                h, w = dif.shape
                for row, col in zip(y, x, strict=True):
                    moved.append(
                        {
                            "seed": s,
                            "x": col,
                            "y": row,
                            "dist": min(row, h - 1 - row, col, w - 1 - col),
                            "change": np.max(
                                np.abs(left[key][row, col] - prior[row, col])
                            ),
                        }
                    )
                margin = (x < 15) | (x >= 1265) | (y < 15) | (y >= 705)
                pair.append(
                    {
                        "seed": s,
                        "raw_equal": pm.digest(old / "linear.raw") == m["raw"],
                        "changed_pixels": len(y),
                        "outside_border": int((~margin).sum()),
                        "historical_ms": median(times[key]["ms"]),
                        "ms": m["ms"],
                    }
                )
        scores = qualify(audit, {}, SCENE, left, right, stats)
        ok = all_ok and scores["qualified"]
        mid = sorted(hot, key=lambda r: r["ms"])[1]
        record = {
            k: mid[k]
            for k in ("mode", "ms", "trace", "gpu", "idle", "den", "detail", "other")
        }
        record.update(
            {
                "spp": np.mean([x["avg_spp"] for x in hot]),
                "cycles_historical_ms": hist,
                "max_cmd": max(f["max_ms"] for f in frames if f["mode"] == mode),
                **scores,
                "clean": ok,
                "historical_ratio": hist / mid["ms"] if ok else "",
            }
        )
        summary.append(record)
        print(mode, record)
    save(d / "price.csv", summary)
    save(d / "hot.csv", frames)
    if pair:
        save(d / "pixel_diff.csv", pair)
    if moved:
        save(d / "moved.csv", moved)


if __name__ == "__main__":
    ledger(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
