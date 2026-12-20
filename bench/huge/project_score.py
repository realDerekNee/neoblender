"""Matched, timed Cycles tiers. A Metal build preference is never a native frame."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

import numpy as np
from audit import HALVES, SEEDS, cross, gate
from official import PINNED
from run import LIMIT, build_time
from score import ROOT, quality, read, rgb

BASE = ROOT / "r3"
TITLES = {
    "junk": "Junk Shop",
    "spring": "Spring",
    "barber": "Barbershop",
    "sprite": "Sprite Fright",
    "shot": "Barbershop   /   11_01_A",
}
ROIS = {
    "junk": (980, 210, 1590, 860),
    "spring": (600, 85, 1570, 808),
    "barber": (725, 195, 1725, 890),
    "sprite": (570, 125, 1560, 925),
    "shot": (750, 130, 1750, 945),
}


def timing(rows, paired_only=False):
    if paired_only:
        # For shots that cannot qualify as native, keep a raw measured
        # cold/repeat pair without promoting it to a convergence measurement.
        if (
            len(rows) != 1
            or rows[0]["spp"] != 32
            or rows[0]["seed"] != SEEDS[0]
            or len(rows[0]["ms"]) != 2
            or not all(math.isfinite(t) and t > 0 for t in rows[0]["ms"])
        ):
            raise ValueError("expected two actual 32-spp frame times")
        return tuple(rows[0]["ms"])
    if len(rows) != 5 or [(r["spp"], r["seed"], len(r["ms"])) for r in rows] != [
        *((32, k, 4 if k == SEEDS[0] else 1) for k in SEEDS),
        *((128, k, 1) for k in HALVES),
    ]:
        raise ValueError("unmatched budget or reference set")
    if not all(math.isfinite(x) and x > 0 for r in rows for x in r["ms"]):
        raise ValueError("invalid time")
    return rows[0]["ms"][0], median(rows[0]["ms"][1:])


def validate_transport(settings):
    if (
        settings["backend"] != "GPU"
        or settings["rt"] != "ON"
        or settings["use_adaptive_sampling"]
        or settings["use_denoising"]
        or settings["res"][1] != 1080
    ):
        raise ValueError("wrong backend, settings or film")
    if any(active and samples for _, active, samples in settings["layers"]):
        raise ValueError("unmatched per-layer sample overrides")


def geometry(a, b):
    if (
        a[:2] + a[6:] != b[:2] + b[6:]
        or not sum(a[:2])
        or not sum(a[6:])
        or sum(a[4:6])
        or not sum(b[4:6])
    ):
        raise ValueError("mismatched geometry or ineffective preference")


def capture(folder, scene, backend, probe):
    p = read(folder)
    job = p["job"]
    if (
        job["scene"] != scene
        or job["sha256"] != PINNED[scene]
        or job["backend"] != backend
        or job["debug"] != probe
        or job["strategy"] != "build"
        or p["project"]["script_fail"]
        or not 0 < p["footprint"] <= LIMIT
    ):
        raise ValueError(f"invalid capture {folder}")
    validate_transport(p["transport"])
    if scene == "sprite" and (
        p["transport"].get("persistent") is not False
        or job.get("max_states") != 4194304
    ):
        raise ValueError("missing sprite memory controls")
    log = (folder / "run.log").read_text(errors="replace")
    before = log.split("RESULT ", 1)[0]
    if (
        "RESULT " not in log
        or "Blender quit" not in log
        or "Traceback (most recent call last)" in before
    ):
        raise ValueError(f"incomplete {folder}")
    # Ignore intermediate power-of-two progress messages. Require a final
    # 32-sample summary for every active view layer, including both fog layers.
    if probe:
        actual = re.findall(r"\| Rendered (\d+) samples in [\d.]+ seconds\s*\n", before)
        if job.get("max_states"):
            queue = re.findall(r"GPU queue concurrent states: (\d+),", before)
            if len(queue) != len(actual) or any(
                int(q) > job["max_states"] for q in queue
            ):
                raise ValueError(f"unconfirmed state cap {queue}")
        if actual != ["32" for _, active, _ in p["transport"]["layers"] if active]:
            raise ValueError(f"unconfirmed sample counts {actual}")
        if (
            "Hardware Ray-Tracing: On" not in log
            or p["metal"] <= 0
            or p["bvh_ms"] != build_time(p["intervals"])["bvh_ms"]
        ):
            raise ValueError("failed Metal RT probe")
        if len(p["rows"]) != 1 or (p["rows"][0]["spp"], p["rows"][0]["seed"]) != (
            32,
            SEEDS[0],
        ):
            raise ValueError("wrong probe")
    else:
        timing(p["rows"], paired_only=len(p["rows"]) == 1)
    frames = [
        (int(s), int(k), float(t))
        for s, k, t in re.findall(r"^FRAME (\d+) (\d+) ([\d.]+)$", before, re.MULTILINE)
    ]
    recorded = [(r["spp"], r["seed"], t) for r in p["rows"] for t in r["ms"]]
    if frames != recorded:
        raise ValueError("elapsed time or sample count differs from render log")
    for row in p["rows"]:
        with (folder / f"{row['spp']}-{row['seed']}.rgb").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != row["rgb_sha256"]:
                raise ValueError(f"changed film in {folder}")
    p["missing_requests"] = sorted(
        set(re.findall(r"WARNING Image file (.*?) does not exist", before))
    )
    p["drivers"] = sorted(set(re.findall(r"Invalid driver on (.+)", before)))
    return p


def bias(a, b):
    # Keep each pixel exactly once, even for cinematic widths not divisible by four.
    def grid(img):
        return np.array(
            [
                [tile.mean() for tile in np.array_split(strip, 4, axis=1)]
                for strip in np.array_split(img, 4, axis=0)
            ]
        )

    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid film")
    if np.any(grid(b) <= 0):
        raise ValueError("undefined relative block error")
    errors = 100 * (grid(a) / grid(b) - 1)
    energy = 100 * (a.mean() / b.mean() - 1)
    channels = 100 * (a.mean((0, 1)) / b.mean((0, 1)) - 1)
    nrmse = 100 * np.sqrt(np.sum((a - b) ** 2) / np.sum(b**2))
    ok = (
        abs(energy) <= 2
        and abs(channels).max() <= 3
        and abs(errors).max() <= 6
        and nrmse <= 6
    )
    return {
        "energy": energy,
        "nrmse": nrmse,
        "worst_block": abs(errors).max(),
        "channel": channels.tolist(),
        "passed": bool(ok),
    }


def scores(scene, im, refs):
    x, y, r, t = ROIS[scene]
    return {
        "full": [quality(im, z).tolist() for z in refs],
        "crop": [quality(im[y:t, x:r], z[y:t, x:r]).tolist() for z in refs],
        "split": cross(im, *refs),
    }


def match(a, b):
    return all(
        gate(np.array(x), np.array(y), a["split"], b["split"])
        for k in ("full", "crop")
        for x, y in zip(a[k], b[k], strict=True)
    )


def evaluate(scene):
    c, h = [BASE / "main" / scene / k for k in ("cycles", "hybrid")]
    cp, hp = [BASE / "probe" / scene / k for k in ("cycles", "hybrid")]
    a, b, u, v = [capture(p, scene, p.name, p in (cp, hp)) for p in (c, h, cp, hp)]
    for other in (b, u, v):
        for key in ("transport", "version", "blender"):
            if a[key] != other[key]:
                raise ValueError(f"{scene} {key} changed")
        for key in ("dependencies", "kernel_files", "rigs", "max_states"):
            fallback = False if key == "rigs" else None
            if a["job"].get(key, fallback) != other["job"].get(key, fallback):
                raise ValueError(f"different {key}")
        for key in (
            "nodes",
            "images",
            "missing",
            "materials",
            "layers",
            "glass",
            "particles",
            "objects",
            "compositor",
        ):
            if a["project"][key] != other["project"][key]:
                raise ValueError(f"{scene} {key} changed")
    geometry(u["build_queries"], v["build_queries"])
    geometry(u["build_queries"], b["build_queries"])
    if scene in ("sprite", "barber") and not a["job"].get("rigs"):
        raise ValueError("missing production rig")
    w, height = a["transport"]["res"]

    def hdr(p):
        return np.fromfile(p, "<f4").reshape(height, w, 3).astype(np.float64)

    def mean(p):
        return sum(hdr(p / f"128-{k}.rgb") for k in HALVES) / 2

    if a["job"]["sweep"] != b["job"]["sweep"]:
        raise ValueError("unmatched schedules")
    paired_only = len(a["rows"]) == 1
    if paired_only:
        linear = bias(hdr(h / f"32-{SEEDS[0]}.rgb"), hdr(c / f"32-{SEEDS[0]}.rgb"))
    else:
        linear = bias(mean(h), mean(c))
        refs = [[rgb(p / f"128-{k}.png") for k in HALVES] for p in (c, h)]
    trials = []
    for seed in SEEDS[:1] if paired_only else SEEDS:
        x, y = [rgb(p / f"32-{seed}.png") for p in (c, h)]
        if x.shape != (height, w, 3):
            raise ValueError("wrong film")
        if paired_only:
            trials.append(
                {
                    "seed": seed,
                    "pair": quality(y, x).tolist(),
                    "pass_common": None,
                    "pass_own": None,
                }
            )
            continue
        baseline = scores(scene, x, refs[0])
        common = scores(scene, y, refs[0])
        own = scores(scene, y, refs[1])
        trials.append(
            {
                "seed": seed,
                "cycles": baseline,
                "common": common,
                "own": own,
                "pair": quality(y, x).tolist(),
                "pass_common": match(common, baseline),
                "pass_own": match(own, baseline),
            }
        )
        print(
            scene,
            seed,
            *[round(t["split"], 6) for t in [baseline, common, own]],
            flush=True,
        )

    def costs(main, probe):
        first, steady = timing(main["rows"], paired_only=paired_only)
        return {
            "open_ms": main["open_ms"],
            "prep_ms": main["prep_ms"],
            "first_ms": main["prep_ms"] + first,
            "steady_ms": steady,
            "bvh_ms": probe["bvh_ms"],
            "window_ms": probe["window_ms"],
            "metal": probe["metal"],
            "footprint": probe["footprint"],
            "sweep_peak": main["footprint"],
            "queries": probe["build_queries"],
        }

    left, right = costs(a, u), costs(b, v)
    limits = all(
        right[k] <= left[k] for k in ("metal", "footprint", "sweep_peak", "bvh_ms")
    )
    requests = sorted(set(u["missing_requests"] + v["missing_requests"]))
    quality_ok = (
        not paired_only
        and not a["project"]["missing"]
        and linear["passed"]
        and all(t["pass_common"] and t["pass_own"] for t in trials)
        and not requests
    )
    return {
        "title": TITLES[scene],
        "engine": "Cycles on both sides",
        "native": False,
        "native_speedup": None,
        "paired_only": paired_only,
        "input": a["job"]["sha256"],
        "settings": a["transport"],
        "crop": ROIS[scene],
        "linear": linear,
        "requests": requests,
        "missing": a["project"]["missing"],
        "drivers": a["drivers"],
        "cycles": left,
        "policy": right,
        "trials": trials,
        "policy_quality": quality_ok,
        "limits": limits,
        "time_ratios": {k: left[k] / right[k] for k in ("steady_ms", "first_ms")},
    }


def export(folder, scenes):
    rows = []
    for scene in scenes:
        data = evaluate(scene)
        (folder / f"{scene}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
        )
        for key in ("cycles", "policy"):
            rows.append(
                dict(
                    scene=scene,
                    backend=key,
                    **data[key],
                    native=False,
                    policy_quality=data["policy_quality"],
                    limits=data["limits"],
                )
            )
    with (folder / "times.csv").open("w") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("scenes", nargs="+", choices=list(TITLES))
    args = ap.parse_args()
    export(args.folder, args.scenes)
