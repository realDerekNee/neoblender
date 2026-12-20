"""Compare GPU vs project CPU composition from exactly the same traced buffers.

Never change the score input. Pair by frame index before taking medians.
"""

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
from check_repeats import check
from native_score import require_project_compositor
from PIL import Image
from run import LIMIT, ROOT
from score import read


def compose_times(trace, post):
    if not (len(trace["ms"]) == len(post["rows"]) == len(trace["handoff_ms"]) == 4):
        raise ValueError("four matched calls required")
    rows = []
    for i, p in enumerate(post["rows"]):
        row = {
            "trace_ms": trace["ms"][i],
            "gpu_ms": trace["trace_ms"][i],
            "visibility_ms": trace["resolve_ms"][i],
            "handoff_ms": trace["handoff_ms"][i],
            "post_ms": p["ms"],
            **{k + "_ms": v for k, v in p["phases_ms"].items()},
        }
        if abs(sum(p["phases_ms"].values()) - p["ms"]) > 1e-5 or not all(
            np.isfinite(v) and v >= 0 for v in row.values()
        ):
            raise ValueError("bad timer")
        row["total_ms"] = row["trace_ms"] + row["handoff_ms"] + row["post_ms"]
        rows.append(row)
    return rows


def compare_images(folders, logs, i):
    frames = []
    previews = []
    for folder, log in zip(folders, logs, strict=True):
        raw = (folder / f"{i}.rgb").read_bytes()
        if hashlib.sha256(raw).hexdigest() != log["rows"][i]["sha"]:
            raise ValueError("bad composed output")
        frames.append(np.frombuffer(raw, "<f4").astype(np.float64))
        with Image.open(folder / f"{i}.png") as im:
            previews.append(np.array(im.convert("RGB"), dtype=np.int16))
    d = abs(frames[0] - frames[1])
    g = abs(previews[0] - previews[1])
    return {
        "nrmse_pct": 100 * np.linalg.norm(d) / np.linalg.norm(frames[0]),
        "max_linear": float(d.max()),
        "png_pixels": int(np.count_nonzero(g.any(axis=-1))),
        "max_8bit": int(g.max()),
        "over_1": int(np.count_nonzero((g > 1).any(axis=-1))),
    }


def measurement(key, tag, alternate, root):
    trace = read(root / tag / key)
    folders = [root / ("c" + tag) / key, root / alternate / key]
    cpu, gpu = logs = list(map(read, folders))
    require_project_compositor(cpu)
    if (
        gpu["args"]["compositor"] != "gpu"
        or gpu["requested"] != "gpu"
        or gpu["configured"] != ["GPU", "FULL"]
        or gpu["project_device"] != cpu["configured"]
    ):
        raise ValueError("GPU override missing")
    for p in logs:
        if (
            p["args"]["source"] != tag
            or p["sha256"] != trace["sha256"]
            or p["key"] != key
            or p["passes"] != cpu["passes"]
            or p["view"] != cpu["view"]
            or p["look"] != cpu["look"]
            or not 0 < p["footprint"] <= LIMIT
            or not 0 < p["compiler_inclusive_upper"] <= 27 << 30
        ):
            raise ValueError("unpaired measurements")
    checkfile = check(root, tag, key)
    rows = []
    for kind, log in zip(["CPU", "GPU"], logs, strict=True):
        for i, row in enumerate(compose_times(trace, log)):
            rows.append({"scene": key, "mode": kind, "index": i + 1, **row})
    result = {
        "cpu": statistics.median(r["total_ms"] for r in rows[1:4]),
        "gpu": statistics.median(r["total_ms"] for r in rows[5:8]),
        "cpu_post": statistics.median(r["post_ms"] for r in rows[1:4]),
        "gpu_post": statistics.median(r["post_ms"] for r in rows[5:8]),
        "differences": [compare_images(folders, logs, i) for i in range(4)],
        "cpu_repeats": checkfile,
        "gpu_identical": len({row["sha"] for row in gpu["rows"]}) == 1,
    }
    return rows, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag")
    p.add_argument("gpu")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = []
    report = {}
    for key in ("spring", "junk"):
        calls, report[key] = measurement(key, args.tag, args.gpu, ROOT / "r4")
        rows.extend(calls)
    with (args.out / "phases.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "compositor.json").write_text(
        json.dumps(report, allow_nan=False, indent=2)
    )
