"""Reconcile device work vs warm wall-clock costs without equating a path with a ray.

No driver instrumentation is enabled during measurements. Counts from the
adaptive lists are camera samples only, never a count of secondary bounces.
"""

import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

from paired_pacing import save
from physics_r2_report import read
from product_linear import load
from trace_general import PRODUCTS

ALL = (153, 155, 156, 158, 159, 160)


def sampling(frame, pixels, spp, adaptive):
    marks = re.findall(r"nb: active (\d+)/(\d+) after (\d+)", frame)
    if not adaptive:
        assert not marks and "adapt 0.000" in frame
        return pixels * spp
    assert marks
    count = prev = 0
    active = pixels
    for left, total, end in marks:
        assert int(total) == pixels and 0 <= int(left) <= pixels
        assert prev < int(end) <= spp
        count += (int(end) - prev) * active
        active = int(left)
        prev = int(end)
    return count + (spp - prev) * active


def key(r):
    return (r["scene"], int(r["seed"]), r["mode"])


def collect(root, n):
    d = root / f"round{n}"
    index = load(d / "batch.json")
    jobs = {
        (r["scene"], r["job"]["seed"], r["variant"]): r["job"]
        for r in index["cross" if n in (156, 159) else "jobs"]
    }
    times = defaultdict(list)
    for f in read(d / "frames.csv"):
        times[key(f)].append(f)
    data = []
    med = {}
    for r in read(d / "cases.csv"):
        k, _seed, _mode = idx = key(r)
        j = jobs[idx]
        product = k in PRODUCTS
        path = Path(r["path"])
        folder = path.parent if product else d / k / path.stem
        log = (folder / "gpu.log").read_text()
        frames = re.split(r"hb: metal (?:wf|pso) ", log)[1:]
        assert len(frames) == j["runs"], (folder, len(frames))
        frames = frames[1:4]
        values = []
        for h, f in zip(frames, times[idx], strict=True):
            gpu = float(re.search(r"gpu kernel\s+([\d.]+) ms", h)[1])
            idle = re.search(r"submit overlap=.* idle=([\d.]+)", h)
            active = sampling(h, path.stat().st_size // 12, j["spp"], product)
            cmd = re.search(
                r"commands n=(\d+) p50=([\d.]+) p99=([\d.]+) max=([\d.]+)", h
            )
            assert cmd and "ray limits traversal=0 shadow=0 bounce=0" in h
            row = {
                "round": n,
                **f,
                "gpu": gpu,
                "idle": float(idle[1]) if idle else "",
                "commands": int(cmd[1]),
                "p50": float(cmd[2]),
                "p99": float(cmd[3]),
                "max_cmd": float(cmd[4]),
                "camera_samples": active,
                "gpu_ns_per_sample": gpu * 1e6 / active,
                "display_changed": r["display_changed"],
            }
            data.append(row)
            values.append(row)
        med[idx] = {
            name: median(float(x[name]) for x in values)
            if values[0][name] != ""
            else ""
            for name in [
                "gpu",
                "idle",
                "commands",
                "camera_samples",
                "gpu_ns_per_sample",
            ]
        }
    findings = []
    for row in read(d / "impacts.csv"):
        k, seed, _mode = idx = key(row)
        ctrl = [med[(k, seed, z)] for z in (("base",) if n == 158 else ("base", "end"))]
        item = {
            "round": n,
            **{
                q: row[q]
                for q in (
                    "scene",
                    "seed",
                    "mode",
                    "applicable",
                    "display_valid",
                    "equal",
                    "control_consistent",
                    "delta_ms",
                    "delta_trace",
                    "drift_ms",
                )
            },
        }
        for attr, num in med[idx].items():
            if num == "":
                item[attr] = item["base_" + attr] = item["delta_" + attr] = ""
            else:
                c = median(m[attr] for m in ctrl)
                item[attr] = num
                item["base_" + attr] = c
                item["delta_" + attr] = num - c
        item["pct_gpu"] = 100 * item["delta_gpu"] / item["base_gpu"]
        item["drift_gpu"] = (
            abs(ctrl[0]["gpu"] - ctrl[1]["gpu"]) if len(ctrl) > 1 else ""
        )
        item["same_samples"] = all(
            m["camera_samples"] == item["camera_samples"] for m in ctrl
        )
        findings.append(item)
    return data, findings


def ledger(root, ns):
    frames = []
    all_rows = []
    for n in ns:
        rows, stats = collect(root, n)
        print(n, len(stats), len(rows), max(x["max_cmd"] for x in rows), flush=True)
        frames.extend(rows)
        all_rows.extend(stats)
    dest = root / f"round{max(ns)}"
    save(dest / "kernel-hot.csv", frames)
    save(dest / "kernel-pairs.csv", all_rows)


if __name__ == "__main__":
    ledger(Path(sys.argv[1]).resolve(), tuple(map(int, sys.argv[2:])) or ALL)
