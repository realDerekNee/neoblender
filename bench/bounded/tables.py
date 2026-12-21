"""Recheck the recorded intervals. Regenerate phase, frame and experiment tables."""
import argparse
import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

from audit import LIMIT_NS, coverage


def key(meta):
    return tuple(str(meta[k]) for k in ("ticket", "scene", "seed", "slot", "tag"))


def summary(rows):
    peak = max(rows, key=lambda r: r["gpu_ns"])
    return dict(commands=len(rows), peak_ms=peak["gpu_ns"] / 1e6,
                ge_100ms=sum(r["gpu_ns"] >= LIMIT_NS for r in rows),
                gt_60Hz=sum(r["gpu_ns"] * 60 > 1_000_000_000 for r in rows),
                peak_slot=peak["slot"], peak_seed=peak["seed"], peak_frame=peak["frame"],
                peak_seq=peak["seq"], phase=peak["phase"], group=peak["group"],
                first=peak["first"], rows=peak["rows"], segment=peak["segment"])


def groups(records, *keys):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[k] for k in keys)].append(row)
    return result


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify(folder):
    runs = json.loads((folder/"runs.json").read_text())
    metadata = {key(r): r for r in runs}
    if len(metadata) != len(runs):
        raise ValueError("duplicate run")
    raw = defaultdict(list)
    with gzip.open(folder/"commands.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            for k in ["seq", "frame", "group", "first", "rows", "segment", "depth", "lanes",
                      "last", "start_ns", "end_ns", "gpu_ns"]:
                if row[k] != "":
                    row[k] = int(row[k])
            cmds = raw[key(row)]
            if (row["seq"] != len(cmds) or row["start_ns"] <= 0 or row["gpu_ns"] <= 0
                    or row["end_ns"] - row["start_ns"] != row["gpu_ns"]):
                raise ValueError(f"invalid command {row}")
            cmds.append(row)
    if raw.keys() != metadata.keys():
        raise ValueError("missing or unregistered runs")

    frames, phases = [], []
    by_arm = defaultdict(list)
    hot = defaultdict(list)
    for run, meta in metadata.items():
        rows = raw[run]
        count = len(meta["ms"])
        if len(rows) != meta["commands"] or any(not -1 <= r["frame"] < count for r in rows):
            raise ValueError(f"invalid frame or command count {run}")
        coverage(rows, *meta["size"], count, meta.get("spp"), meta.get("sample_group"),
                 meta.get("adaptive"))
        arm = meta["scene"], meta["arm"]
        by_arm[arm].extend(rows)
        hot[arm].extend(meta["ms"][1:])
        for (frame,), entries in groups(rows, "frame").items():
            prefix = {k: meta[k] for k in ["ticket", "scene", "seed", "slot", "tag", "arm"]}
            prefix.update(frame=frame, mode="setup" if frame < 0 else "cold" if frame == 0 else "warm")
            frames.append(dict(**prefix, wall_ms=meta["ms"][frame] if frame >= 0 else "",
                               **summary(entries)))
            for chunk in groups(entries, "phase").values():
                phases.append(dict(**prefix, **summary(chunk)))
    totals = [dict(scene=k[0], arm=k[1], warm=len(hot[k]),
                   median_ms=round(statistics.median(hot[k]), 6) if hot[k] else "", **summary(rows))
              for k, rows in by_arm.items()]
    return totals, frames, phases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    totals, frames, phases = verify(args.folder)
    if args.write:
        for name, rows in [("summary", totals), ("frames", frames), ("phases", phases)]:
            write(args.folder/(name+".csv"), rows)
    for r in totals:
        print(r["scene"], r["arm"], r["commands"], r["peak_ms"], r["phase"], r["median_ms"])
    if any(r["ge_100ms"] for r in totals if r["arm"] == "new"):
        raise SystemExit("new scheduler exceeded limit")
