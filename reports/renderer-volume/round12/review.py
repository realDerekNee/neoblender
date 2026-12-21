"""Recompute the main R12 comparisons from archived seed-level data.
Python 3.9+ standard library, offline. For original pixel / ledger validation
use the full Studio folder's reproduce scripts documented in METHOD.md.
"""

import csv
from functools import lru_cache
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent / "proof"


@lru_cache(None)
def read(name):
    with (BASE / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def select(name, **where):
    return [r for r in read(name) if all(r[k] == str(v) for k, v in where.items())]


def values(name, column, **where):
    rows = select(name, **where)
    result = {int(r["seed"]): float(r[column]) for r in rows}
    assert result and len(result) == len(rows)
    return result


def red():
    print("CPU F36   Neo minus Cycles      before      after     paired   wet-spot")
    for roi, table, arm, n, m in [
        ("tiny", "fresh", "stock", 32, 32),
        ("body", "wide", "cpu", 3, 6),
    ]:
        for part in ("transmission", "all"):
            a = values(table + "-seeds", "R", arm=arm, branch=part)
            c = values(table + "-seeds", "R", arm="cycles", branch=part)
            b = values("marginal-seeds", "R", region=roi, arm="marginal", branch=part)
            wet = values(
                "trace-effect-seeds",
                "delta",
                region=roi,
                branch=part,
                group="wet_surface_spot",
            )
            total = values(
                "trace-effect-seeds", "delta", region=roi, branch=part, group="all"
            )
            assert a.keys() == b.keys() == wet.keys() == total.keys()
            assert (len(a), len(c)) == (n, m)
            delta = fmean(b[s] - a[s] for s in a)
            assert max(abs(total[s] - (b[s] - a[s])) for s in a) < 2e-6
            before, after = [fmean(v.values()) - fmean(c.values()) for v in (a, b)]
            for src, expected in [(table, before), ("marginal", after)]:
                filt = {
                    "experiment": {
                        "fresh": "stock",
                        "wide": "body256",
                        "marginal": roi,
                    }[src]
                }
                [row] = select(src + "-ci", component=part, **filt)
                assert abs(float(row["delta"]) - expected) < 1e-9
            print(
                f"{roi} {part:<22} {before:+.6f}  {after:+.6f}  {delta:+.6f}  {fmean(wet.values()):+.6f}"
            )


def product():
    print("Metal                              mean dR          mean RMSE")
    for frame in (16, 36):
        for region in ("body", "bottle"):
            title = dict(frame=frame, region=region)
            ref = values("linear-reference", "R", **title)
            assert len(ref) == 8
            for step in ("raw", "oidn", "final"):
                dif, err = [], []
                for mode in ("fixed", "marginal"):
                    args = dict(**title, stage=step, mode=mode)
                    v = values("stage-seeds", "linear_R", **args)
                    rmse = values("stage-seeds", "rmse", **args)
                    assert v.keys() == rmse.keys() == {0, 8111, 13763, 23791}
                    dif.append(fmean(v.values()) - fmean(ref.values()))
                    err.append(fmean(rmse.values()))
                    [r] = select("stage-means", **args)
                    assert abs(float(r["dR"]) - dif[-1]) < 1e-8
                    assert abs(float(r["rmse"]) - err[-1]) < 1e-8
                print(
                    f"F{frame} {region:<8} {step:<6}   {dif[0]:+.6f} -> {dif[1]:+.6f}     {err[0]:.3f} -> {err[1]:.3f}"
                )


def glints():
    print("F16 seed 0 / threshold 165    segments  longest")
    for mode in ("cycles-2048", "fixed", "no-prior", "adaptive", "marginal"):
        for row in select(
            "glints",
            mode=mode,
            seed="ref" if mode == "cycles-2048" else "0",
            threshold=165,
        ):
            lengths = []
            prev = 1030
            for pair in row["intervals"].split():
                a, b = map(int, pair.split("-"))
                assert prev + 1 < a <= b < 1128
                lengths.append(b - a + 1)
                prev = b
            runs = len(lengths)
            longest = max(lengths, default=0)
            assert (sum(lengths), runs, longest) == tuple(
                int(row[k]) for k in ("lit", "runs", "longest")
            )
            print(f"{mode:<13} {row['stage']:<15} {runs:6d} {longest:8d}")


if __name__ == "__main__":
    red()
    product()
    glints()
