"""Repeat the R3 full, crop and linear tests on actual native frames.

Only read finished captures here. All tracer and compositor invocations are
independent of this process. Preserve failed numerical and scope checks.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from audit import HALVES, SEEDS
from native_score import compare, require_project_compositor
from project_score import BASE, ROIS, bias, match, scores
from run import LIMIT, ROOT
from score import read, rgb


def split_control(native, cycles):
    """Diagnostics only. The strict mean-film NRMSE remains the acceptance rule."""
    a, b = native
    c, d = cycles
    reference = (c * d).mean()
    if reference <= 0 or not math.isfinite(reference):
        raise ValueError("invalid reference")
    # Noise in each independent half averages down by two in a mean.
    nc = float(((a - b) ** 2).mean() / (4 * reference))
    cc = float(((c - d) ** 2).mean() / (4 * reference))
    signed = float(((a - c) * (b - d)).mean() / reference)
    return {
        "cycles_noise_pct": math.sqrt(cc) * 100,
        "native_noise_pct": math.sqrt(nc) * 100,
        "signed_cross": signed,
        "residual_pct": math.sqrt(max(0, signed)) * 100,
    }


def accept(series, linear, equivalent_transport):
    complete = [trial["seed"] for trial in series] == list(SEEDS)
    display = complete and all(
        trial["pass_common"] and trial["pass_own"] for trial in series
    )
    return {
        "display": display,
        "linear": linear["passed"],
        "equivalent_transport": equivalent_transport,
        "eligible": bool(display and linear["passed"] and equivalent_transport),
    }


def sweep(
    key, snapshot, first, prefix, cycles_prefix="", *, native_spp=32, controls=None
):
    result = compare(
        key, snapshot, first, "c" + first, cycles_prefix, native_spp=native_spp
    )
    if result["geometry"] != result["cycles_geometry"]:
        raise ValueError("primitive count mismatch")
    settings = result["settings"]
    w, h = settings["res"]
    cdir = BASE / (cycles_prefix + "main") / key / "cycles"
    base = ROOT / "r4"
    source = read(base / snapshot / key)
    graph = json.loads((base / snapshot / key / "native.json").read_text())
    result["material_limits"] = sorted(
        {limit for m in graph["materials"] for limit in m["node_graph"]["limits"]}
    )
    result["transport_review"] = sorted({note[1] for note in result["notes"]})
    if settings["volume_bounces"] > 0 and any(
        11 <= leaf[0] <= 13
        for m in graph["materials"]
        for leaf in m["node_graph"]["leaves"]
    ):
        result["transport_review"].append(
            "heterogeneous extinction and volume scattering"
        )
    if any(
        leaf[0] == 0 and leaf[2][26] != 0
        for m in graph["materials"]
        for leaf in m["node_graph"]["leaves"]
    ):
        result["transport_review"].append("projected subsurface sampling")
    all_rows = {}

    def get_pair(seed, spp):
        tag = first if seed == SEEDS[0] else prefix + str(seed)
        if seed in HALVES and controls is not None:
            tag = controls + str(seed)
        post = base / ("c" + tag) / key
        n, p = read(base / tag / key), read(post)
        require_project_compositor(p)
        for folder, rec in ((base / tag / key, n), (post, p)):
            records = [
                json.loads(line[7:])
                for line in (folder / "run.log").read_text().splitlines()
                if line.startswith("RESULT ")
            ]
            if len(records) != 1 or any(rec[k] != v for k, v in records[0].items()):
                raise ValueError("result and execution log differ")
            if (
                rec["args"]["tag"] != folder.parent.name
                or rec["lock"] != source["lock"]
            ):
                raise ValueError("tag or shared lease differs")
            if not (
                0 < rec["footprint"] <= LIMIT
                and 0 < rec["compiler_inclusive_upper"] <= 27 << 30
            ):
                raise ValueError("memory budget")
            if rec["sha256"] != source["sha256"] or rec["key"] != key:
                raise ValueError("asset mix")
        if (
            n.get("replay") is not None
            or not np.array_equal(
                np.asarray(n.get("effective_controls", graph["camera"][6:9]), "f4"),
                np.asarray(graph["camera"][6:9], "f4"),
            )
            or n.get("border") is not None
            or n["args"]["source"] != snapshot
            or p["args"]["source"] != tag
            or (n["spp"], n["seed"], n["width"], n["height"]) != (spp, seed, w, h)
        ):
            raise ValueError("budget, seed or render mismatch")
        if len(n["ms"]) != len(p["rows"]) or p["passes"] != (
            [0, 1, 2] if key == "junk" else [0]
        ):
            raise ValueError("incomplete passes")
        if any(p[field] != settings[field] for field in ("view", "look")):
            raise ValueError("view changed")
        for i, row in enumerate(p["rows"]):
            with (post / f"{i}.rgb").open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != row["sha"]:
                    raise ValueError("corrupt native film")
        all_rows[seed] = {
            "seed": seed,
            "spp": spp,
            "tag": tag,
            "footprint": max(source["footprint"], n["footprint"], p["footprint"]),
            "metal": n["metal"],
            "bvh_ms": n["bvh_ms"],
            "compiler_upper": max(
                rec["compiler_inclusive_upper"] for rec in (source, n, p)
            ),
        }
        cycles_spp = 128 if seed in HALVES else 32
        return cdir / f"{cycles_spp}-{seed}", post / "0"

    def linear(path):
        raw = (
            np.fromfile(path.with_suffix(".rgb"), "<f4")
            .reshape(h, w, 3)
            .astype(np.float64)
        )
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite film")
        return raw

    def image(path):
        arr = rgb(path.with_suffix(".png"))
        if arr.shape != (h, w, 3):
            raise ValueError("wrong size")
        return arr

    halves = [get_pair(seed, 128) for seed in HALVES]
    c, n = [[linear(pair[i]) for pair in halves] for i in range(2)]
    linear_gate = bias(sum(n) * 0.5, sum(c) * 0.5)
    result["split_control"] = split_control(n, c)
    result["linear"] = linear_gate
    del c, n
    common, own = [[image(pair[i]) for pair in halves] for i in range(2)]
    trials = []
    for seed in SEEDS:
        cp, npth = get_pair(seed, native_spp)
        x, y = image(cp), image(npth)
        baseline = scores(key, x, common)
        a = scores(key, y, common)
        b = scores(key, y, own)
        trials.append(
            {
                "seed": seed,
                "cycles": baseline,
                "common": a,
                "own": b,
                "pass_common": match(a, baseline),
                "pass_own": match(b, baseline),
            }
        )
    # A matching setting does not prove estimator/closure equivalence.
    # MikkTSpace, heterogeneous scatter and SSS still need a transport review.
    result["gate"] = accept(
        trials,
        linear_gate,
        not result["transport_review"] and not result["material_limits"],
    )
    result["crop"] = ROIS[key]
    result["trials"] = trials
    result["sweep"] = list(all_rows.values())
    peak = max(row["footprint"] for row in all_rows.values())
    result["neo"]["all_seeds_peak"] = peak
    result["observed_resources"] = all(
        result["neo"][k] <= result["cycles"][k]
        for k in ("metal", "footprint", "all_seeds_peak", "bvh_ms")
    )
    result["raw_ratios"] = {
        k: result["cycles"][k] / result["neo"][k] for k in ("first_ms", "steady_ms")
    }
    result["same_quality_speedup"] = (
        result["raw_ratios"] if result["gate"]["eligible"] else None
    )
    return result


def export(info, path):
    path.write_text(json.dumps(info, indent=2, allow_nan=False, ensure_ascii=False))
    with path.with_suffix(".csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "seed",
                "test",
                "crop",
                "reference_seed",
                "psnr",
                "ssim",
                "detail_psnr",
                "split_error",
            )
        )
        for trial in info["trials"]:
            for k in ("cycles", "common", "own"):
                for region in ("full", "crop"):
                    for seed, values in zip(HALVES, trial[k][region], strict=True):
                        writer.writerow(
                            (trial["seed"], k, region, seed, *values, trial[k]["split"])
                        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=["spring", "junk"])
    parser.add_argument("snapshot")
    parser.add_argument("first")
    parser.add_argument("prefix")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cycles-prefix", default="")
    args = parser.parse_args()
    info = sweep(args.key, args.snapshot, args.first, args.prefix, args.cycles_prefix)
    export(info, args.output)
    print(
        args.key,
        info["gate"],
        info["linear"],
        info["split_control"],
        info["observed_resources"],
    )
