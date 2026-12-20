"""Recompute both fully sampled 13-frame tables using only checked-in CSV and the stdlib."""

from pathlib import Path
from math import isclose
import csv, sys

names = ("phone", "stage", "perfume")
frames = (*range(1, 60, 5), 60)
fields = ("psnr", "ssim", "detail")


def read(folder, k):
    with (folder / (k + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check(folder, version):
    timing, halves, quality, raw, summary = [
        read(folder, k) for k in ("timing", "halves", "quality", "batches", "summary")
    ]
    assert [len(r) for r in (timing, halves, quality, raw, summary)] == [39, 78, 39, 312, 3]

    def key(r):
        return (r["scene"], int(r["frame"]))

    assert {key(r) for r in timing} == {(n, i) for n in names for i in frames}
    assert len({r["native_sha"] for r in timing}) == len({r["reference_sha"] for r in timing}) == 39
    a0 = read(folder, "first-half")
    assert len(a0) == 39
    for t in timing:
        batches = [r for r in raw if key(r) == key(t)]
        assert len(batches) == 8
        for i, r in enumerate(batches):
            assert (int(r["i"]), int(r["seed"]), int(r["samples"])) == (i, 117 + 7919 * i, 256)
            assert "GPU" in r["device"] and r["view"] == "AgX"
            assert isclose(float(r["net"]), float(r["seconds"]) - float(r["base"])) and float(r["net"]) > 0
        a, b = [sum(float(r["net"]) for r in part) for part in (batches[:4], batches[4:])]
        for k, c in zip(
            ("cycles_a_s", "cycles_b_s", "cycles2048_s", "faster_half_s"), (a, b, a + b, min(a, b))
        ):
            assert isclose(float(t[k]), c)
        assert 0 < float(t["trace_s"]) + float(t["oidn_s"]) <= float(t["native_s"]) + 0.00001
        assert int(t["spp"]) == dict(phone=640, stage=112, perfume=176)[t["scene"]]
        for k, c in [("speed_half", min(a, b)), ("speed2048", a + b)]:
            assert isclose(float(t[k]), c / float(t["native_s"]))
        tests = [r for r in halves if key(r) == key(t)]
        assert sorted(r["target"] for r in tests) == ["A", "B"]
        for r in tests:
            ok = all(float(r[k]) >= float(r["other_" + k]) for k in fields)
            assert str(ok) == r["passed"]
        both = all(r["passed"] == "True" for r in tests)
        assert t["both"] == str(both)
        assert t["screen_10"] == str(both and float(t["speed_half"]) >= 10)
        (q,) = [r for r in quality if key(r) == key(t)]
        assert q["version"] == version
        (a_row,) = [r for r in a0 if key(r) == key(t)]
        assert a_row["native_sha"] == t["native_sha"] and a_row["first"] == t["first"]
        for field in ("native_s", "cycles_a_s"):
            assert isclose(float(a_row[field]), float(t[field]))
        (target_a,) = [r for r in tests if r["target"] == "A"]
        assert all(a_row[k] == target_a[k] for k in fields)
    for n in names:
        (d,) = [r for r in summary if r["scene"] == n]
        rows = [r for r in timing if r["scene"] == n]
        assert len(rows) == int(d["frames"]) == 13
        for k in ("native_s", "trace_s", "oidn_s", "cycles2048_s", "faster_half_s"):
            assert isclose(float(d[k]), sum(float(r[k]) for r in rows))
        for k in ("first", "both", "screen_10"):
            assert int(d[k]) == sum(r[k] == "True" for r in rows)
        for k, c in [("2048", "cycles2048_s"), ("_half", "faster_half_s")]:
            assert isclose(float(d["speed" + k]), float(d[c]) / float(d["native_s"]))
            assert isclose(float(d["min" + k]), min(float(r["speed" + k]) for r in rows))
        full = [r for r in quality if r["scene"] == n]
        assert isclose(max(abs(float(r["worst"])) for r in full), float(d["peak"]))
        for k in (*fields, "mae", "outliers", "over10", "p99_tile"):
            assert isclose(sum(float(r[k]) for r in full) / 13, float(d[k]))
        for k in fields:
            assert isclose(
                float(d["min_margin_" + k]),
                min(float(r[k]) - float(r["other_" + k]) for r in halves if r["scene"] == n),
            )
        print(
            version,
            n,
            d["both"],
            "dual quality passes,",
            d["screen_10"],
            "also at 10x,",
            round(float(d["speed_half"]), 3),
            "timing ratio",
        )
    return timing, raw


def verify(out):
    old, before = check(out / "frozen", "R5")
    cur, after = check(out, "R6")
    assert before == after
    assert all(
        r[k] == s[k]
        for r, s in zip(old, cur)
        for k in ("scene", "frame", "source_sha", "ir_sha", "reference_sha", "reference_source_sha")
    )
    baseline = read(out, "prior-batches")
    assert len(baseline) == 130
    assert len({(r["scene"], r["frame"], r["i"]) for r in baseline}) == 130
    assert all(row in after for row in baseline)
    groups = read(out, "process")
    for n in names:
        selected = [g for g in groups if g["scene"] == n]
        assert [int(f) for g in selected for f in g["frames"].split()] == list(frames)
        for g in selected:
            t = [r for r in cur if r["scene"] == n and r["frame"] in g["frames"].split()]
            assert [r["first"] for r in t] == ["True"] + ["False"] * (len(t) - 1)
            assert isclose(sum(float(r["native_s"]) for r in t), float(g["render_s"]))
            assert 0 < float(g["render_s"]) <= float(g["through_png_s"]) <= float(g["seconds"])
        ratio = sum(float(r["faster_half_s"]) for r in cur if r["scene"] == n) / sum(
            float(g["seconds"]) for g in selected
        )
        print(n, "timing ratio with process costs", round(ratio, 3))
    print("Original 130 records retained. Added", len(after) - len(baseline), "independent batches.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
