"""Archive an interrupted sequence without certifying unpaired frames."""

from pathlib import Path
import csv, math, sys

shots = ("phone", "stage", "perfume")
indices = (*range(1, 60, 5), 60)


def capture(out):
    from evidence import load, table
    from references import base, root, key, frames
    from sequence_report import digest
    from lease import canonical
    from PIL import Image
    import numpy as np

    assert indices == frames
    records, cycles, all_native = [], [], []
    for n in shots:
        path = base / "edition" / n
        costs = load(path / "cost.jsonl")
        assert len({r["name"] for r in costs}) == len(costs)
        for r in costs:
            f = int(r["name"]) + 1
            src = path / (r["name"] + ".nb")
            png = src.with_suffix(".png")
            assert src.read_bytes() == (Path("target/vol4/film") / n / src.name).read_bytes()
            with Image.open(png) as im:
                assert im.size == (1920, 1080)
                im.verify()
            all_native.append(dict(scene=n, frame=f, native_sha=digest(png), source_sha=digest(src), **r))
        for i in indices:
            (r,) = [r for r in all_native if r["scene"] == n and r["frame"] == i]
            k = key(n, i)
            ref = root / "hero" / k
            assert canonical(path / f"{i-1:03d}.nb") == canonical(ref / (k + ".nb"))
            ledger = ref / "timings.jsonl"
            data = load(ledger) if ledger.is_file() else []
            for j, line in enumerate(data):
                a = np.load(ref / f"sample{j:03d}.npy", mmap_mode="r")
                assert a.shape == (1080, 1920, 3)
                cycles.append(dict(scene=n, frame=i, **line))
            records.append(
                dict(
                    scene=n,
                    frame=i,
                    native_s=r["total"] / 1000,
                    first=r["first"],
                    samples=256 * len(data),
                    half_a_s=sum(row["net"] for row in data[:4]) if len(data) >= 4 else "",
                    half_b_s=sum(row["net"] for row in data[4:]) if len(data) == 8 else "",
                    source_sha=r["source_sha"],
                    native_sha=r["native_sha"],
                )
            )
    for name, rows in [
        ("checkpoint", records),
        ("checkpoint-batches", cycles),
        ("checkpoint-native", all_native),
    ]:
        table(out / (name + ".csv"), rows)


def verify(out):
    def rows(name):
        with (out / (name + ".csv")).open() as f:
            return list(csv.DictReader(f))

    a, b, c = map(rows, ["checkpoint", "checkpoint-batches", "checkpoint-native"])
    key = lambda r: (r["scene"], int(r["frame"]))
    assert len(a) == 39 and {key(r) for r in a} == {(n, i) for n in shots for i in indices}
    assert len(c) == len({key(r) for r in c}) == len({r["native_sha"] for r in c})
    assert {key(r) for r in b} <= {key(r) for r in a}
    for rec in a:
        (row,) = [r for r in c if key(r) == key(rec)]
        assert row["native_sha"] == rec["native_sha"] and row["source_sha"] == rec["source_sha"]
        assert math.isclose(float(row["total"]) / 1000, float(rec["native_s"]))
        data = [r for r in b if key(r) == key(rec)]
        assert 0 <= len(data) <= 8 and len(data) * 256 == int(rec["samples"])
        for j, r in enumerate(data):
            assert (int(r["i"]), int(r["seed"]), int(r["samples"])) == (j, 117 + 7919 * j, 256)
            assert r["view"] == "AgX" and "GPU" in r["device"]
            assert (
                math.isclose(float(r["net"]), float(r["seconds"]) - float(r["base"])) and float(r["net"]) > 0
            )
        for i, col in enumerate(("half_a_s", "half_b_s")):
            part = data[i * 4 : i * 4 + 4]
            if len(part) == 4:
                assert math.isclose(sum(float(x["net"]) for x in part), float(rec[col]))
            else:
                assert not rec[col]
    for n in shots:
        rows_n = [r for r in a if r["scene"] == n]
        print(
            n,
            "native",
            sum(r["scene"] == n for r in c),
            "of 60, sampled seconds",
            round(sum(float(r["native_s"]) for r in rows_n), 3),
            "A, B",
            *[sum(bool(r[k]) for r in rows_n) for k in ("half_a_s", "half_b_s")],
            "partial",
            [(r["frame"], r["samples"]) for r in rows_n if int(r["samples"]) % 1024],
        )
    print("batches", len(b), "of 312")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if sys.argv[2:] == ["capture"]:
        capture(out)
    verify(out)
