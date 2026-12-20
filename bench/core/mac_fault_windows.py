"""Cross-check completed, locked product groups with macOS GPU recovery events, offline."""

import csv
import datetime as dt
import re
import subprocess
import sys
from pathlib import Path

# Query only recovery signatures. Retain timestamps, never usernames, PIDs or log payloads.
PREDICATE = (
    'process != "log" AND (eventMessage CONTAINS "IOGPUCommandBufferCallbackError" OR '
    '(process == "WindowServer" AND eventMessage CONTAINS "aid GPU restart recovery"))'
)


def events(start, end, *, reader=subprocess.check_output):
    text = reader(
        [
            "/usr/bin/log",
            "show",
            "--style",
            "compact",
            "--start",
            start.strftime("%F %T"),
            "--end",
            (end + dt.timedelta(seconds=1)).strftime("%F %T"),
            "--predicate",
            PREDICATE,
        ],
        text=True,
    )
    if not text.startswith("Timestamp"):
        raise ValueError("no macOS log header")
    times = set()
    for line in text.splitlines()[1:]:
        # macOS logs /usr/bin/log invocations including their predicates.
        # Do not mistake the query itself for a callback or a GPU restart.
        if " log[" in line and "com.apple.log:" in line:
            continue
        if "IOGPUCommandBufferCallbackError" in line or "aid GPU restart recovery" in line:
            times.add(dt.datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S.%f"))
    return sorted(times)


def intervals(folder, receipts_only=False):
    # Archived queues may have stopped before obtaining a lease for a job.
    # Iterate over actual receipts in this mode. Still require a valid log,
    # lease and receipt timestamp for every measurement we publish.
    logs = folder.glob("*.log")
    if receipts_only:
        logs = (receipt.with_suffix(".log") for receipt in folder.glob("*.jsonl"))
    for path in sorted(logs):
        if path.stem.endswith("_cyclecontrol"):
            receipt = folder / "cycles_check" / (path.stem.removesuffix("_cyclecontrol") + ".json")
        else:
            receipt = path.with_suffix(".jsonl")
        if not receipt.exists():
            raise ValueError(f"missing receipt {path.name}")
        starts = re.findall(r"^(?:clear / flock \+ PID|renderer-core / FIFO) \d+ (\S+)$", path.read_text(), re.MULTILINE)
        if not starts:
            raise ValueError(f"no lease {path.name}")
        # Conservative: the guard logs the start rounded down to whole
        # seconds. Receipt is created *after* the child has finished.
        start = dt.datetime.fromisoformat(starts[-1])
        end = dt.datetime.fromtimestamp(receipt.stat().st_mtime)
        if end < start or end - start > dt.timedelta(minutes=6):
            raise ValueError(f"invalid receipt mtime for {path.name}, use the original local artifacts")
        yield path.stem, start, end


def measured_ranges(windows):
    """Do not scan long periods occupied by other workers between leases."""
    intervals_by_time = sorted((start, end) for _, start, end in windows)
    if not intervals_by_time:
        raise ValueError("no measurement windows")
    start, end = intervals_by_time[0]
    for a, b in intervals_by_time[1:]:
        if a > end + dt.timedelta(seconds=1):
            yield start, end
            start = a
        end = max(end, b)
    yield start, end


def audit(folder, *, reader=subprocess.check_output, receipts_only=False):
    windows = list(intervals(folder, receipts_only))
    times = {event for a, b in measured_ranges(windows) for event in events(a, b, reader=reader)}
    collisions = []
    with (folder / "recoveries.csv").open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["group", "acquired_local", "receipt_local", "recovery_timestamps_inside"])
        for name, start, end in windows:
            n = sum(start <= t <= end for t in times)
            writer.writerow([name, start.isoformat(), end.isoformat(timespec="microseconds"), n])
            if n:
                collisions.append(name)
    print(folder.name, len(windows), "groups, affected", collisions)
    return collisions


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    found = []
    receipts = sys.argv[2:3] == ["--receipts-only"]
    for stage in sys.argv[3 if receipts else 2:]:
        assert stage.startswith("round") and stage[5:].isdecimal()
        found.extend(audit(root / stage, receipts_only=receipts))
    if found:
        raise SystemExit("Exclude and rerun the affected groups")
