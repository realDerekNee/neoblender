"""First half controls for all 39 positions. No two-way verdicts or extrapolation."""

from pathlib import Path
from references import base, root, key, names, frames
from evidence import table, score, load
from sequence_report import digest
import sys


def scan(out, tag):
    d = base / ("edition" if tag == "R5" else "../vol6/" + tag)
    out.mkdir(exist_ok=True, parents=True)
    records = []
    for n in names:
        costs = load(d / n / "cost.jsonl")
        for f in frames:
            (entry,) = [r for r in costs if int(r["name"]) + 1 == f]
            native = d / n / (entry["name"] + ".png")
            src = native.with_suffix(".nb")
            assert src.read_bytes() == (base / "edition" / n / src.name).read_bytes()
            anchor = root / "hero" / key(n, f)
            reference = anchor / "reference-1024.png"
            timing = load(anchor / "timings.jsonl")[:4]
            assert len(timing) == 4 and all(
                row["seed"] == 117 + 7919 * i and row["samples"] == 256 for i, row in enumerate(timing)
            )
            dur = entry["total"] / 1000
            cy = sum(x["net"] for x in timing)
            records.append(
                dict(
                    scene=n,
                    frame=f,
                    native_s=dur,
                    cycles_a_s=cy,
                    ratio_a=cy / dur,
                    first=entry["first"],
                    native_sha=digest(native),
                    reference_a_sha=digest(reference),
                    **score(native, reference)
                )
            )
        current = [r for r in records if r["scene"] == n]
        print(
            n,
            len(current),
            round(sum(r["cycles_a_s"] for r in current) / sum(r["native_s"] for r in current), 3),
            flush=True,
        )
    table(out / "first-half.csv", records)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    for tag in sys.argv[2:]:
        scan(out / "frozen" if tag == "R5" else out, tag)
