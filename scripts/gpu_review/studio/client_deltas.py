"""Offline per-PID deltas for clients.jsonl. Write JSONL to stdout only.

Each window spans *two* IORegistry reads. Do not assign its full counter
delta to a Metal command or treat an overlapping submission as preemption.
A vanished client, changed population or counter reset has no valid delta.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from clients import group, identify


def _parts(sample):
    by_pid = defaultdict(list)
    for row in sample["clients"]:
        if row["pid"] is not None:
            by_pid[row["pid"]].append(row)
    return by_pid


def _buckets(parts):
    # Duplicate AppUsage rows have no stable sequence number, even under
    # one registry ID and API. Match the population, never the list order.
    out = defaultdict(list)
    for p in parts:
        out[p["client_id"], p["creator"], p["api"]].append(p["accumulatedGPUTime"])
    return out


def _total(parts):
    counts = [c["accumulatedGPUTime"] for c in parts]
    return sum(counts) if counts and None not in counts else None


def _last(parts):
    return max((c["lastSubmittedTime"] for c in parts if c["lastSubmittedTime"] is not None), default=None)


def _state(first, second):
    if not first:
        return "new"
    if not second:
        return "gone"
    if any(x["client_id"] is None or x["accumulatedGPUTime"] is None for x in first + second):
        return "missing"
    left, right = _buckets(first), _buckets(second)
    if left.keys() != right.keys() or any(len(left[k]) != len(right[k]) for k in left):
        return "changed"
    # Sorted order statistics can only increase under any permutation
    # of independent monotonic counters. Otherwise at least one reset.
    for k in left:
        if any(a > b for a, b in zip(sorted(left[k]), sorted(right[k]))):
            return "reset"
    before, after = _last(first), _last(second)
    if None not in (before, after) and before > after:
        return "reset"
    return "matched"


def intervals(previous, current):
    """Return one row per PID. Raw driver units are preserved."""
    old, new = _parts(previous), _parts(current)
    processes = {p["pid"]: p for p in previous["processes"] + current["processes"]}
    left, right = ([s[k]["uptime_ns"] for k in ("begin", "end")] for s in (previous, current))
    if not left[0] <= left[1] <= right[0] <= right[1]:
        raise ValueError("non-monotonic or overlapping sample clocks")
    for pid in sorted(old.keys() | new.keys()):
        a, b = old[pid], new[pid]
        info = processes.get(pid, {})
        client = (b or a)[0]
        name = info.get("name") or client["creator"]
        state = _state(a, b) if previous["registry"] == current["registry"] else "registry_changed"
        before, after = _total(a), _total(b)
        last = _last(b)
        # The idle slots may keep an old value indefinitely. Report only
        # newly observed timestamps inside this bracket as overlap candidates.
        stamps = {x["lastSubmittedTime"] for x in b} - {x["lastSubmittedTime"] for x in a}
        times = sorted(t for t in stamps if t is not None and left[0] <= t <= right[1])
        yield dict(pid=pid, ppid=info.get("ppid"), name=name, owner=client["owner"],
                   group=info.get("group") or group(name), state=state, registry=current["registry"],
                   previous_uptime_ns=left, current_uptime_ns=right, utilization=current["utilization"],
                   slots=[len(a), len(b)], accumulatedGPUTime=[before, after],
                   delta_gpu_raw=after-before if state == "matched" else None,
                   lastSubmittedTime=last, submissions_if_uptime_ns=times)


def deltas(path, worker_pid=None):
    prev = None
    with Path(path).open() as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] in ("gap", "start", "stop"):
                prev = None
            if row["kind"] != "sample":
                continue
            if worker_pid is not None:
                identify(row, worker_pid)
            if prev is not None:
                yield from intervals(prev, row)
            prev = row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--worker-pid", type=int)
    parser.add_argument("--active", action="store_true", help="omit only unchanged idle rows")
    args = parser.parse_args()
    for row in deltas(args.path, args.worker_pid):
        if args.active and row["delta_gpu_raw"] == 0 and not row["submissions_if_uptime_ns"]:
            continue
        print(json.dumps(row, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
