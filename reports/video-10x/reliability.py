"""Separate successful wall times from the total cost of reported GPU errors."""
import csv
import json
import re
import shutil
import statistics as st
from pathlib import Path
from bench import SCRATCH

OUT = Path(__file__).parent
shutil.copyfile(SCRATCH / "stress.jsonl", OUT / "stress.jsonl")
failure_log = SCRATCH / "failed-trials.log"
failures = []
if failure_log.exists():
    for entry in failure_log.read_text().strip().split("\n\n"):
        if not entry.strip():
            continue
        scene, label, key, ms = entry.strip().splitlines()[0].split()
        error = re.search(r'Err\s*`? value: "([^"]+)"', entry)
        failures.append((scene, key, label, float(ms), error[1] if error else "GPU error"))
with (OUT / "failures.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["scene", "key", "label", "process_ms", "error"])
    w.writerows(failures)
runs = [json.loads(line) for p in ("runs", "stress") for line in (OUT / f"{p}.jsonl").read_text().splitlines()]
with (OUT / "reliability.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["scene", "key", "set", "completed", "failed", "median_ms", "failed_ms", "ms_per_success", "hashes"])
    for s, k in [("interior", "k3-10-1.3"), ("perfume", "k1-12-1.0")]:
        for key in ("d4", k):
            for label in ("trial", "stress", "combined"):
                kind = ("trial", "stress") if label == "combined" else label
                good = [r for r in runs if r["scene"] == s and r["key"] == key and r["label"].startswith(kind)]
                lost = [t for scene, q, l, t, _ in failures if (scene, q) == (s, key) and l.startswith(kind)]
                times = [r["process_ms"] for r in good]
                if times:
                    w.writerow([s, key, label, len(good), len(lost), st.median(times), sum(lost),
                                (sum(times) + sum(lost))/len(times), len({r["sha256"] for r in good})])
