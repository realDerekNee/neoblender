"""Check encoder totals, stage medians, dispatch counts and comparison invariants."""
import csv, math
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def verify(prefix):
    leases = {r["ticket"]: r for r in read("leases")}
    rows = read(prefix + "-frames")
    summary = read(prefix + "-medians")
    meta = read(prefix + "-bindings")
    assert len(rows) == 24 and len(summary) == 4
    for scene in ("h", "c"):
        data = [r for r in rows if r["scene"] == scene]
        ticket, = {r["ticket"] for r in data}
        assert leases[ticket]["outcome"] == "accepted" and leases[ticket]["scored"] == "False"
        assert "".join(r["arm"] for r in data) == "AAABBBBBBAAA"
        assert [(int(r["order"]), int(r["frame"])) for r in data] == [
            (i, j) for i in range(4) for j in range(3)
        ]
        is_phone = scene == "h"
        for row in data:
            compact = is_phone and prefix == "updated" and row["arm"] == "B"
            counts = {k[:-2]: int(v) for k, v in row.items() if k.endswith("_n") and v}
            assert sum(counts.values()) == int(row["encoders"])
            assert (row["scene_cached"] == "true") == (row["frame"] != "0")
            cold, warm = ((12, 0 if compact else 2) if is_phone else (1, 0))
            assert int(row["builds"]) == (cold if row["frame"] == "0" else warm)
            if is_phone:
                groups = 20 if compact else 36
                assert counts == dict(adaptive=8, dilate=8, resolve=groups, **{
                    stage: 10 * groups for stage in ("queues", "shade", "intersect", "shadow")
                })
            else:
                assert counts == {"fused": 4}
        for side in ("A", "B"):
            hot = [r for r in data if r["arm"] == side and r["frame"] != "0"]
            line, = [r for r in summary if r["scene"] == scene and r["arm"] == side]
            for key, val in line.items():
                if key.endswith("_ms") and val:
                    assert math.isclose(float(val), median(float(r[key]) for r in hot), abs_tol=0.000051)
        def layout(proc):
            return {(r["kind"], r["item"]) for r in meta if r["scene"] == scene
                    and r["process"].startswith(str(proc) + "-")}
        a, b, c, d = map(layout, range(4))
        assert a and a == d and b == c
        if is_phone and prefix == "updated":
            assert {kind for kind, text in a ^ b} == {"grid"}
        else:
            assert a == b
    print(prefix, len(rows), "frames,", sum(int(r["encoders"]) for r in rows), "timestamp intervals")


if __name__ == "__main__":
    for name in ("gpu", "updated"):
        verify(name)
