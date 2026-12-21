"""Pair Metal completions by ID, preserve overlap and audit camera strip coverage."""
import argparse
import csv
from decimal import Decimal
import gzip
import json
from pathlib import Path
import re
from collections import defaultdict


LIMIT_NS = 100_000_000


def seconds_to_ns(s):
    return int(Decimal(s) * 1_000_000_000)


def events(lines):
    begun = {}
    done = {}
    for raw in lines:
        kind, sequence, *args = raw.rstrip("\n").split("\t")
        seq = int(sequence)
        if kind == "B":
            frame, phase, label = args
            if seq in begun:
                raise ValueError(f"duplicate submit {seq}")
            begun[seq] = (int(frame), phase, label)
        elif kind == "E":
            status, start, end = args
            a, b = seconds_to_ns(start), seconds_to_ns(end)
            if seq in done or status != "4" or not 0 < a < b:
                raise ValueError(f"invalid completion {seq} {args}")
            done[seq] = a, b
        else:
            raise ValueError(f"unknown event {kind}")
    if not begun or begun.keys() != done.keys() or set(begun) != set(range(len(begun))):
        raise ValueError(f"unmatched command IDs {begun.keys() ^ done.keys()}")
    for seq in range(len(begun)):
        frame, phase, label = begun[seq]
        start, end = done[seq]
        yield dict(seq=seq, frame=frame, **decode(phase, label), label=label,
                   start_ns=start, end_ns=end, gpu_ns=end-start)


def decode(text, label):
    name, *parts = text.split()
    row = dict(phase=name, group="", first="", rows="", segment="", depth="", lanes="", last="")
    if name == "wave":
        group, first, rows, depth, lanes = map(int, parts)
        row.update(group=group, first=first, rows=rows, depth=depth, lanes=lanes)
    elif name == "fused":
        end, first, rows = map(int, parts)
        m = re.search(r"spp (\d+)\.\.(\d+)", label)
        if m:
            start, stop = map(int, m.groups())
            if stop != end:
                raise ValueError("fused label mismatch")
            row.update(depth=stop-start)
        row.update(group=end, first=first, rows=rows)
    elif name == "instance":
        group, phase, first, rows, last, *segment = parts
        stage = ("camera", "visibility")[int(phase)]
        row.update(phase=stage, group=int(group), first=int(first), rows=int(rows),
                   last=int(last=="true"), segment=int(segment[0]) if segment else 0)
    elif name == "oidn":
        row.update(phase=f"oidn-{parts[0]}")
    elif name == "guide":
        match = re.search(r"ideal guide (\d+)\+(\d+) (\d+)x(\d+)", label)
        if match:
            x, y, _, h = map(int, match.groups())
            row.update(first=y, rows=h, group=x)
    return row


def coverage(entries, width, height, runs, samples=None, group_size=None, adaptive=None):
    # A packed tail trades sensor rows for job rows. Only the final
    # dispatch shortens. No active pixel may disappear from the receipt.
    ends = [samples] * runs
    packed = {}
    if adaptive:
        if not group_size or not samples or len(adaptive["frames"]) != runs:
            raise ValueError("missing adaptive receipts")
        for frame, info in enumerate(adaptive["frames"]):
            hist = info["histogram"]
            if (len(hist) != samples+1 or sum(hist) != width * height or
                    any(n < 0 or n and (s == 0 or s % group_size) for s, n in enumerate(hist)) or
                    max(i for i, n in enumerate(hist) if n) != info["max"]):
                raise ValueError("invalid adaptive sample histogram")
            ends[frame] = info["max"]
            slots = info["packed_slots"]
            if slots:
                first = info["packed_from"]
                work = sum(max(0, i-first)*n for i, n in enumerate(hist))
                if (width % 8 or height % 8 or not 0 < slots <= width * height // 64 or
                        first % group_size or work != slots * 64 * group_size):
                    raise ValueError("invalid packed job count")
                ends[frame] = first + group_size
                packed[frame, "camera", first // group_size] = 8*((slots + width//8 - 1)//(width//8))
    covered = defaultdict(int)
    # Deduplicate strips within each sample group, but never across frames.
    groups = defaultdict(dict)
    closed = set()
    prior = {}
    seen = set()
    for r in entries:
        stage = r["phase"]
        if stage not in ("camera", "visibility", "fused", "wave"):
            continue
        frame = r["frame"]
        if not 0 <= frame < runs:
            raise ValueError(f"out-of-range frame {frame}")
        seen.add(frame)
        k = frame, stage, r["group"]
        if (frame, r["group"]) in closed:
            raise ValueError(f"work after group close {k}")
        if r["last"]:
            closed.add((frame, r["group"]))
        dims = r["depth"], r["lanes"]
        if groups[frame, stage].setdefault(r["group"], dims) != dims:
            raise ValueError(f"group changed depth or lane count {k}")
        first, rows, segment = r["first"], r["rows"], r["segment"] or 0
        if segment:
            if prior.get(k) != (first, rows, segment-1):
                raise ValueError(f"discontinuous continuation {k} {r}")
        else:
            if first != covered[k] or rows <= 0:
                raise ValueError(f"noncontiguous row band {k} {r}")
            covered[k] += rows
        prior[k] = first, rows, segment
    if seen != set(range(runs)):
        raise ValueError("missing camera work")
    expected = dict(packed)
    for r in entries:
        if r["lanes"]:
            expected[r["frame"], "wave", r["group"]] = (r["lanes"] + width-1)//width
    for k, n in covered.items():
        if n != expected.get(k, height):
            raise ValueError(f"missing or extra rows {k} {n} vs {expected.get(k, height)}")
    for (frame, stage), spans in groups.items():
        end = 0
        for group, (depth, _) in spans.items():
            if stage in ("wave", "fused"):
                # Older unlabelled fused commands only supply the end.
                depth = depth or (group - end)
                start = group if stage == "wave" else group - depth
            else:
                start, depth = group * (group_size or 1), group_size or 1
            if start != end or depth <= 0:
                raise ValueError(f"sample gap {frame} {stage} {group} at {end}")
            end += depth
        if ends[frame] is not None and end != ends[frame]:
            raise ValueError(f"sample count {frame} {stage} {end} vs {ends[frame]}")
        if stage == "camera" and group_size and any((frame, i) not in closed for i in spans):
            raise ValueError(f"missing group close {frame}")
        if stage == "visibility" and spans != groups.get((frame, "camera")):
            raise ValueError(f"visibility mismatch {frame}")
    return len(covered)


def audit(folder):
    meta = json.loads((folder/"result.json").read_text())
    with (folder/"gpu.tsv").open() as f:
        records = list(events(f))
    if len(records) != meta["commands"]:
        raise ValueError("count mismatch")
    samples, size = meta.get("spp"), meta.get("sample_group")
    adaptive = None
    if any(r["phase"] == "camera" for r in records):
        payload = next(line[7:] for line in (folder/"stdout").read_text().splitlines()
                       if line.startswith("RESULT "))
        receipt = json.loads(payload)
        samples, size = receipt["spp"], receipt["sample_group"]
        adaptive = receipt.get("adaptive")
        if "submissions" in receipt:
            # The Rust loop reports the same raw device intervals as the
            # external observer, with start and end rounded independently.
            trace = [r for r in records if r["phase"] in ("camera", "visibility")]
            if len(trace) != len(receipt["submissions"]):
                raise ValueError("missing observed trace")
            for r, submit in zip(trace, receipt["submissions"]):
                address = [r["frame"], r["group"], int(r["phase"] == "visibility"),
                           r["first"], r["rows"], r["segment"]]
                if address != submit[:6] or abs(r["gpu_ns"] - 1e6 * submit[6]) > 2:
                    raise ValueError(f"observer and renderer disagree {address} {submit}")
    groups = coverage(records, *meta["size"], len(meta["ms"]), samples, size, adaptive)
    return meta, records, groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--limit", action="store_true", help="fail on any command >=100 ms")
    args = p.parse_args()
    failed = False
    with (gzip.open if args.csv.suffix == ".gz" else open)(args.csv, "wt", newline="") as f:
        writer = None
        for folder in args.folders:
            meta, records, groups = audit(folder)
            peak = max(r["gpu_ns"] for r in records)
            failed |= peak >= LIMIT_NS
            print(folder, len(records), "commands", groups, "groups", peak / 1e6, "ms")
            for r in records:
                row = {k: meta[k] for k in ["ticket", "slot", "tag", "scene", "seed"]}
                row.update(r)
                if writer is None:
                    writer = csv.DictWriter(f, lineterminator="\n", fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    if failed and args.limit:
        raise SystemExit("GPU duration exceeded")


if __name__ == "__main__":
    main()
