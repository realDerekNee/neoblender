"""Verify a stopped queue without filling missing records or weakening verify_six."""

from pathlib import Path
from math import isclose
from hashlib import sha256
import sys
from verify_six import read, names, frames, fields


def snapshot(out):
    import numpy as np
    from references import root, key
    from evidence import load, table

    ledger, index, groups = [], [], []
    for row in read(out, "first-half"):
        n, i = row["scene"], int(row["frame"])
        d = root / "hero" / key(n, i)
        entries = load(d / "timings.jsonl")
        assert len(entries) == 8 if (d / "holdout.png").is_file() else len(entries) < 8
        assert sha256((d / "reference-1024.png").read_bytes()).hexdigest() == row["reference_a_sha"]
        for j, raw in enumerate(entries):
            sample = d / f"sample{j:03d}.npy"
            assert np.load(sample, mmap_mode="r").shape == (1080, 1920, 3)
            ledger.append(dict(scene=n, frame=i, **raw))
        index.append(
            dict(
                scene=n, frame=i, spp=len(entries) * 256, complete=len(entries) == 8, left=8 - len(entries)
            )
        )
    for n in names:
        path = Path("target/vol6/final") / n
        costs = load(path / "cost.jsonl")
        for g in load(path / "process.jsonl"):
            data = [a for a in costs if int(a["name"]) + 1 in g["frames"]]
            groups.append(
                dict(
                    scene=n,
                    frames=" ".join(map(str, g["frames"])),
                    seconds=g["seconds"],
                    render_s=sum(r["total"] for r in data) / 1000,
                    through_png_s=sum(r["png"] for r in data) / 1000,
                )
            )
    table(out / "all-batches.csv", ledger)
    table(out / "index.csv", index)
    if not (out / "process.csv").exists():
        table(out / "process.csv", groups)
    verify_progress(out)


def verify_progress(out):
    def pair(r):
        return r["scene"], int(r["frame"])

    raw = read(out, "all-batches")
    before = read(out, "prior-batches")
    assert len(before) == len({(pair(r), r["i"]) for r in before}) == 130 and all(r in raw for r in before)
    index = read(out, "index")
    cases = [(n, i) for n in names for i in frames]
    assert [pair(r) for r in index] == cases
    done = [pair(r) for r in index if r["complete"] == "True"]
    assert all(pair(r) in cases for r in raw)
    for row in index:
        batch = [r for r in raw if pair(row) == pair(r)]
        assert 4 <= len(batch) <= 8
        assert int(row["spp"]) == len(batch) * 256 and row["complete"] == str(len(batch) == 8)
        assert int(row["left"]) == 8 - len(batch)
        for j, r in enumerate(batch):
            assert (int(r["i"]), int(r["samples"]), int(r["seed"])) == (j, 256, 117 + 7919 * j)
            assert float(r["net"]) > 0 and isclose(float(r["net"]), float(r["seconds"]) - float(r["base"]))
            assert "GPU" in r["device"] and r["view"] == "AgX"
    print(f"{len(raw)}/312 batches, {len(raw)-130} new; {len(done)}/39 complete pairs.")
    for folder in (out / "frozen", out):
        start, times, tests, quality, summary = [
            read(folder, name) for name in ("first-half", "timing", "halves", "quality", "summary")
        ]
        assert [pair(r) for r in start] == cases
        assert [pair(r) for r in times] == [pair(r) for r in quality] == done
        assert read(folder, "batches") == [r for r in raw if pair(r) in done]
        assert len(tests) == 2 * len(done)
        for first in start:
            u = [float(r["net"]) for r in raw if pair(r) == pair(first)]
            assert isclose(sum(u[:4]), float(first["cycles_a_s"]))
            assert isclose(sum(u[:4]) / float(first["native_s"]), float(first["ratio_a"]))
            if pair(first) not in done:
                continue
            (t,) = [r for r in times if pair(r) == pair(first)]
            assert all(first[k] == t[k] for k in ("native_s", "first", "native_sha"))
            assert 0 < float(t["trace_s"]) + float(t["oidn_s"]) <= float(t["native_s"]) + 0.00001
            checks = [r for r in tests if pair(t) == pair(r)]
            assert [r["target"] for r in checks] == ["A", "B"]
            for r in checks:
                assert r["passed"] == str(all(float(r[k]) >= float(r["other_" + k]) for k in fields))
            assert all(checks[0][k] == first[k] for k in fields)
            both = all(r["passed"] == "True" for r in checks)
            assert t["both"] == str(both)
            for k, seconds in [("2048", sum(u)), ("_half", min(sum(u[:4]), sum(u[4:])))]:
                field = "cycles2048_s" if k == "2048" else "faster_half_s"
                assert isclose(seconds, float(t[field]))
                assert isclose(seconds / float(t["native_s"]), float(t["speed" + k]))
            assert t["screen_10"] == str(both and float(t["speed_half"]) >= 10)
        for r in summary:
            subset = [t for t in times if t["scene"] == r["scene"]]
            assert len(subset) == int(r["frames"])
            for k in ("both", "first", "screen_10"):
                assert sum(t[k] == "True" for t in subset) == int(r[k])
            for k in ("native_s", "trace_s", "oidn_s", "faster_half_s", "cycles2048_s"):
                assert isclose(sum(float(t[k]) for t in subset), float(r[k]))
            for k, s in (("_half", "faster_half_s"), ("2048", "cycles2048_s")):
                assert isclose(float(r[s]) / float(r["native_s"]), float(r["speed" + k]))
                assert isclose(min(float(t["speed" + k]) for t in subset), float(r["min" + k]))
    for n in names:
        a = [r for r in start if r["scene"] == n]
        g = [r for r in read(out, "process") if r["scene"] == n]
        assert [int(f) for r in g for f in r["frames"].split()] == list(frames)

        def total(rows, k):
            return sum(float(r[k]) for r in rows)

        assert isclose(total(a, "native_s"), total(g, "render_s"))
        print(
            n,
            len(a),
            "A only",
            round(total(a, "cycles_a_s") / total(a, "native_s"), 3),
            "including process",
            round(total(a, "cycles_a_s") / total(g, "seconds"), 3),
        )
    return len(done)


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    if "snapshot" in sys.argv:
        snapshot(dest)
    else:
        verify_progress(dest)
