"""Compare source and composite repeatability without creating new reference films."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from physics_r2_report import read
from trace_score161 import load, pm, save


def compare(a, b, shape):
    delta = np.abs(a - b)
    diff = np.max(delta, axis=-1)
    count = int(np.count_nonzero(diff))
    y, x = np.unravel_index(np.argmax(diff), shape[:2])
    norm = np.sum(b * b, dtype=np.float64)
    assert norm > 0
    return {
        "nonzero_pixels": count,
        "pixels_over_1e_4": int(np.count_nonzero(diff > 1e-4)),
        "abs_max": diff[y, x],
        "rgb_x": int(x) if count else "",
        "rgb_y": int(y) if count else "",
        "nrmse_pct": float(
            100 * np.sqrt(np.sum(delta * delta, dtype=np.float64) / norm)
        ),
    }


def report(d):
    groups = defaultdict(list)
    for v in read(d / "cases.csv"):
        groups[v["seed"], v["arm"]].append(v)
    data = []
    for (seed, arm), pair in sorted(groups.items()):
        assert {r["order"] for r in pair} == {"AB", "BA"}
        p, q = pair
        assert all(pm.digest(Path(r["file"])) == r["sha"] for r in pair)
        trace = load(Path(p["file"]).parent / "trace/result.json")
        shape = (trace["height"], trace["width"], 3)
        src = []
        dest = []
        for r in pair:
            f = Path(r["file"]).parent
            raw = load(f / "done.json")["film"]
            final = [v["sha"] for v in load(f / "post/result.json")["rows"]]
            assert raw[-1] == r["raw"] and final[-1] == r["sha"]
            assert int(r["drift"]) == int(raw[1] != raw[2])
            src += raw
            dest += final
        z = {
            "seed": seed,
            "arm": arm,
            "raw_unique": len(set(src)),
            "post_unique": len(set(dest)),
            "in_process_raw_changes": sum(int(t["drift"]) for t in pair),
            "in_process_post_changes": int(dest[1] != dest[2])
            + int(dest[4] != dest[5]),
            "repeat_raw_equal": p["raw"] == q["raw"],
            "repeat_post_equal": p["sha"] == q["sha"],
        }
        arrays = [np.fromfile(r["file"], "<f4").reshape(shape) for r in pair]
        z.update(compare(*arrays, shape))
        data.append(z)
    assert len(data) == 6
    save(d / "repeat.csv", data)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve() / f"round{int(sys.argv[2])}")
