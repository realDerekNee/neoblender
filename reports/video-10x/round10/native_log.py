"""Transcribe existing per-frame timestamps, with no new measurement or image generation."""

import csv
import sys
from statistics import median
from bench import p, r, read


def collect(name):
    obj = read(p / f"{name}.json")
    root = r / (name if name.endswith("-64") else "out-" + name)
    if name == "washer-retry":
        root = r / "tail-retry"
        groups = [dict(first=220, stock=obj["jobs"])]
    else:
        groups = obj["groups"]
    for group in groups:
        for task in group["stock"]:
            if not task["file"].startswith("stock-"):
                continue
            lines = (root / f"{group['first']:03}" / task["file"]).read_text().splitlines()
            times = [x.split() for x in lines if x.startswith("frame ") and " at " in x]
            assert len(times) == task["finished"]
            previous = 0.0
            for _, idx, _, elapsed in times:
                current = float(elapsed.removesuffix("s"))
                yield dict(
                    name=name,
                    group=group["first"],
                    frame=int(idx),
                    finished_s=current,
                    interval_s=round(current - previous, 3),
                    code=task["code"],
                )
                previous = current


def check(name, rows):
    selected = [x for x in rows if x["name"] == name]
    expected = list(range(220 if name == "washer-retry" else 0, 240))
    assert [int(x["frame"]) for x in selected] == expected
    values = [float(x["interval_s"]) for x in selected]
    print(
        name,
        len(values),
        min(values),
        median(values),
        max(values),
        [int(x["frame"]) for x in selected if float(x["interval_s"]) < 0.35][:16],
    )


if __name__ == "__main__":
    names = [
        k + s for k in ("grove", "flacon", "carom", "pavilion", "traffic", "washer") for s in ("-64", "")
    ] + ["washer-retry"]
    f = p / "stock-timestamps.csv"
    if "--verify" in sys.argv:
        with f.open() as h:
            rows = list(csv.DictReader(h))
    else:
        rows = [row for name in names for row in collect(name)]
        with f.open("x", newline="") as h:
            w = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for key in names:
        check(key, rows)
