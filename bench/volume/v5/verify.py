"""Verify the delivered measurement tables with only the Python standard library."""

import csv, math, sys
from pathlib import Path


def rows(folder, name):
    with (folder / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def table(folder, name, fields=("scene", "frame")):
    raw = rows(folder, name)
    by = {tuple(r[k] for k in fields): r for r in raw}
    assert len(raw) == len(by), name
    return by


def same(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1.0e-9, abs_tol=1.0e-10), (a, b)


def verify(folder):
    costs = table(folder, "timing")
    batches = table(folder, "batches", ("scene", "frame", "i"))
    halves = table(folder, "halves", ("scene", "frame", "target"))
    totals = table(folder, "summary", ("scene",))
    products = ("phone", "stage", "perfume")
    frames = [*range(1, 60, 5), 60]
    studies = ("crescent", "lantern", "kite", "rose_feet")
    keys = {(s, str(f)) for s in products for f in frames} | {(s, "36") for s in studies}
    assert set(costs) == keys and len(batches) == 344 and len(halves) == 86
    seq = table(folder, "sequence")
    inp = table(folder, "inputs")
    assert set(inp) == keys | {("flask-old", "36")}
    assert set(seq) == {(n, str(i)) for n in products for i in range(1, 61)}
    assert len({r["sha256"] for r in seq.values()}) == 180
    for n in products + studies:
        times = []
        for i in (frames if n in products else [36]):
            key = (n, str(i))
            r = costs[key]
            assert inp[key]["native_source_sha"] == r["source_sha"]
            assert inp[key]["reference_source_sha"] == r["reference_source_sha"]
            if n in products:
                frame = seq[key]
                assert frame["sha256"] == r["native_sha"] and frame["scene_sha"] == r["source_sha"]
                same(frame["total"], r["native_s"])
                same(frame["old_total"], r["prev_s"])
            ms = float(r["native_s"])
            assert ms > 0 and ms + 1e-6 >= sum(float(r[f]) for f in ("trace_s", "oidn_s", "prep_s"))
            chunks = []
            for j in range(8):
                h = batches[(*key, str(j))]
                assert h["view"] == "AgX" and "GPU" in h["device"] and int(h["samples"]) == 256
                assert int(h["seed"]) == 117 + 7919 * j and float(h["base"]) > 0
                dt = float(h["seconds"]) - float(h["base"])
                assert dt > 0
                same(dt, h["net"])
                chunks.append(dt)
            a, b = sum(chunks[:4]), sum(chunks[4:])
            fast = min(a, b)
            for k, x in dict(
                cycles_a_s=a,
                cycles_b_s=b,
                cycles2048_s=a + b,
                faster_half_s=fast,
                speed2048=(a + b) / ms,
                speed_half=fast / ms,
            ).items():
                same(x, r[k])
            both = True
            for t in ("A", "B"):
                g = halves[(*key, t)]
                ok = all(float(g[x]) >= float(g["other_" + x]) for x in ["psnr", "ssim", "detail"])
                assert str(ok) == g["passed"]
                both &= ok
            valid = both and fast / ms >= 10
            assert str(both) == r["both"] and str(valid) == r["screen_10"]
            times.append((ms, a + b, fast, both, valid))
        native, ref, half, passed, screen = map(sum, zip(*times))
        t = totals[(n,)]
        for k, x in dict(
            native_s=native,
            cycles2048_s=ref,
            faster_half_s=half,
            speed2048=ref / native,
            speed_half=half / native,
            min2048=min(s[1] / s[0] for s in times),
            min_half=min(s[2] / s[0] for s in times),
            both=passed,
            screen_10=screen,
            frames=len(times),
        ).items():
            same(x, t[k])
        print(
            n,
            len(times),
            f"{ref/native:.3f}",
            f"{half/native:.3f}",
            f"{min(s[2]/s[0] for s in times):.3f}",
            passed,
            screen,
        )
    check = rows(folder, "boundaries")
    assert sum(int(row["rectangle_hits"]) for row in check) == 42098
    assert sum(int(row["new_vs_replay_bad"]) for row in check) == 0
    assert max(float(row["new_vs_replay_max"]) for row in check) < 1e-5
    assert len(rows(folder, "encode")) == 180
    print("Verified 180 native records, 39 + 4 comparisons, 344 Cycles batches and P10 totals.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
