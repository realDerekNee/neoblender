"""Break down a priced frame without discounting the mandatory compositor yields."""

import re
import sys
from pathlib import Path
from statistics import median

import product_metal as pm
from paired_pacing import save
from physics_r2_report import read
from product_linear import load


def measure(d, row, seeds, records):
    sc, mode = row["scene"], row["mode"]
    runs = [r for r in seeds if (r["scene"], r["mode"]) == (sc, mode)]
    assert len(runs) == 3
    timed = sorted(runs, key=lambda x: float(x["ms"]))[1]
    assert timed["seed"] == row["seed"] and timed["ms"] == row["ms"]
    folder = d / sc / f"{mode}_{timed['seed']}"
    neo = load(folder / "actual.json")
    assert neo["device"] == "metal" and not any(neo["limits"]) and not neo["drift"]
    assert pm.digest(folder / "linear.f32") == timed["hash"] == neo["linear_hash"]
    i = neo["ms"].index(neo["warm_ms"])
    assert i in range(3) and neo["warm_ms"] == float(row["ms"])
    log = (folder / "gpu.log").read_text().split("hb: metal wf")[2:]
    assert len(log) == 3
    frame = log[i]
    g = int(re.search(r"nb: trace idle gaps=(\d+) checkpoint=0 backoff=true", frame)[1])
    n = int(re.search(r"nb: commands n=(\d+)", frame)[1])
    ts = float(re.search(r"hb: gpu kernel\s+([\d.]+) ms", frame)[1])
    assert ts == float(row["gpu_ms"]) > 0
    # Serial Pacing::new(_, true) drains the one command, then requests
    # sleep(3ms) after a 5ms burst. Actual OS wakeup can take longer.
    requested = 3 * g
    rest = neo["trace"][i] - ts - requested
    assert rest >= 0 and 0 <= g <= n
    assert neo["trace"][i] == float(row["trace_ms"])
    assert neo["den"][i] == float(row["denoise_ms"])
    assert (
        abs(neo["trace"][i] + neo["den"][i] + float(row["other_ms"]) - neo["warm_ms"])
        < 1e-5
    )
    cy = median(median(records[f"{sc}_{r['seed']}"]["ms"]) for r in runs)
    assert cy == float(row["cy_ms"])
    first = median(
        load(d / sc / f"{mode}_{r['seed']}" / "actual.json")["first_ms"] for r in runs
    )
    paths = float(timed["avg_spp"]) * 1280 * 720
    assert abs(paths - round(paths)) < 1e-5
    return {
        "scene": sc,
        "mode": mode,
        "qualified": row["qualified"],
        "glossy": row["glossy"],
        "hot_seed": row["seed"],
        "hot_index": i + 1,
        "hot_ms": neo["warm_ms"],
        "lowest_seed_ms": min(float(r["ms"]) for r in runs),
        "highest_seed_ms": max(float(r["ms"]) for r in runs),
        "prewarm_ms": first,
        "primary_paths": round(paths),
        "trace_ms": neo["trace"][i],
        "gpu_timestamp_ms": ts,
        "trace_cmds": n,
        "requested_gaps": g,
        "requested_sleep_ms": requested,
        "trace_remainder_ms": rest,
        "denoise_ms": neo["den"][i],
        "other_ms": row["other_ms"],
        "cy_ms": cy,
        "budget_ms": cy / 10,
        "budget_less_den_other_ms": cy / 10 - neo["den"][i] - float(row["other_ms"]),
        "speed": row["speed"],
    }


def report(root, n):
    assert n in (88, 90, 93, 99, 101, 102, 103, 104, 105)
    d = root / f"round{n}"
    cycle = d / "cycles" if n in (90, 99, 102, 104, 105) else root / "round70/cycles"
    assert 0 < load(d / "lease.json")["seconds"] < 600
    rows = read(d / "speed.csv")
    seeds = read(d / "seed.csv")
    records = load(cycle / "actual.json")
    result = [measure(d, row, seeds, records) for row in rows]
    save(d / "pacing.csv", result)
    for r in result:
        print(
            r["scene"],
            r["mode"],
            *(
                round(float(r[k]), 2)
                for k in (
                    "hot_ms",
                    "trace_ms",
                    "gpu_timestamp_ms",
                    "requested_sleep_ms",
                    "trace_remainder_ms",
                    "denoise_ms",
                    "other_ms",
                    "budget_less_den_other_ms",
                )
            ),
        )


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
