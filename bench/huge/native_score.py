"""First paired trial of the actual Cycles 32 tier. A failed trial rules it out.

This intentionally does not award a speedup on one seed. The other seeds,
linear controls and an independent transport review must then be completed.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from audit import HALVES, SEEDS
from project_score import BASE, bias, capture, match, scores, timing
from run import LIMIT, ROOT, build_time
from score import read, rgb


def trace_costs(export, trace, post):
    for job in (export, trace, post):
        if (
            not 0 < job["footprint"] <= LIMIT
            or not 0 < job["compiler_inclusive_upper"] <= 27 * 2**30
        ):
            raise ValueError("missing memory record or exceeded budget")
    if build_time(trace["intervals"])["bvh_ms"] != trace["bvh_ms"]:
        raise ValueError("inconsistent BVH intervals")
    ms = [
        a + b + c["ms"]
        for a, b, c in zip(trace["ms"], trace["handoff_ms"], post["rows"], strict=True)
    ]
    if len(ms) < 2 or not all(t > 0 and math.isfinite(t) for t in ms):
        raise ValueError("need both first and repeat frames")
    first = (
        1000 * (export["seconds"] + export.get("seal_seconds", 0))
        + trace["load_ms"]
        + post["prep_ms"]
        + ms[0]
    )
    return {
        "open_ms": export["open_ms"],
        "export_ms": export["seconds"] * 1000,
        "load_ms": trace["load_ms"],
        "first_ms": first,
        "steady_ms": float(np.median(ms[1:])),
        "post_setup_ms": post["prep_ms"],
        "trace_ms": trace["ms"],
        "handoff_ms": trace["handoff_ms"],
        "post_ms": [row["ms"] for row in post["rows"]],
        "footprint": max(r["footprint"] for r in (export, trace, post)),
        "metal": trace["metal"],
        "bvh_ms": trace["bvh_ms"],
    }


def require_original(folder, export, trace):
    """Do not bill edited, replayed or cache-primed scenes as original cold frames."""
    args = export["args"]
    if (
        args["action"] != "capture"
        or args.get("edits")
        or args.get("source") != "capture"
        or (folder / "delta.json").exists()
        or trace.get("replay") is not None
        or trace.get("border") is not None
        or export.get("atlas", {}).get("hits", 0)
    ):
        raise ValueError("timings require unedited full export and normal tracing")


def require_project_compositor(post):
    # Historical captures predate the switch and were run unmodified.
    if (
        post["args"].get("compositor", "project") != "project"
        or post.get("requested", "project") != "project"
        or post.get("configured", ["CPU", "AUTO"]) != ["CPU", "AUTO"]
        or post.get("project_device", ["CPU", "AUTO"]) != ["CPU", "AUTO"]
        or (
            "compositor" in post["args"]
            and not {"requested", "project_device", "configured"}.issubset(post)
        )
    ):
        raise ValueError("official score requires the original CPU compositor")


def require_transport(camera, settings):
    for i, keys in enumerate(
        [
            [
                "max_bounces",
                "diffuse_bounces",
                "glossy_bounces",
                "transmission_bounces",
            ],
            [
                "transparent_max_bounces",
                "volume_bounces",
                "blur_glossy",
                "filter_width",
            ],
            [
                "sample_clamp_direct",
                "sample_clamp_indirect",
                "caustics_reflective",
                "caustics_refractive",
            ],
        ]
    ):
        if camera[6 + i] != [settings[k] for k in keys]:
            raise ValueError("changed transport controls")


def compare(key, src, tag, composite, cycles_prefix="", *, native_spp=32):
    if cycles_prefix and not (cycles_prefix.isascii() and cycles_prefix.isalnum()):
        raise ValueError("invalid Cycles capture prefix")
    base = BASE / (cycles_prefix + "main") / key / "cycles"
    c = capture(base, key, "cycles", False)
    measured = capture(
        BASE / (cycles_prefix + "probe") / key / "cycles", key, "cycles", True
    )
    for record in (c, measured):
        if record["job"].get("compositor", "project") != "project" or record.get(
            "configured"
        ) != record.get("project_device"):
            raise ValueError("non-project Cycles compositor in formal timing")
    if c["transport"] != measured["transport"]:
        raise ValueError("different Cycles probe")
    settings = c["transport"]
    first, warm = timing(c["rows"])
    cycles = {
        "first_ms": c["prep_ms"] + first,
        "steady_ms": warm,
        "footprint": measured["footprint"],
        "bvh_ms": measured["bvh_ms"],
        "metal": measured["metal"],
        "all_seeds_peak": c["footprint"],
    }
    folders = [ROOT / "r4" / t / key for t in (src, tag, composite)]
    e, n, p = map(read, folders)
    require_original(folders[0], e, n)
    require_project_compositor(p)
    for record in (e, n, p):
        if record["sha256"] != c["job"]["sha256"] or record["key"] != key:
            raise ValueError("different blend")
    if n["args"]["source"] != src or p["args"]["source"] != tag:
        raise ValueError("unrelated run")
    info = json.loads((folders[0] / "native.json").read_text())
    w, h = settings["res"]
    if (
        [n["width"], n["height"]] != [w, h]
        or info["frame"] != settings["frame"]
        or info["stats"] != e["stats"]
    ):
        raise ValueError("changed resolution or dependencies")
    if not all(p[field] == settings[field] for field in ["view", "look"]):
        raise ValueError("different film transform")
    camera = info["camera"]
    if not np.array_equal(
        np.asarray(n.get("effective_controls", camera[6:9]), dtype=np.float32),
        np.asarray(camera[6:9], dtype=np.float32),
    ):
        raise ValueError("effective path controls differ from project")
    require_transport(camera, settings)
    stats = e["stats"]
    curves = sum(a["count"] * (a["stride"] - 3) for a in info["assets"] if a["stride"])
    g = [stats["triangles"], curves]
    if n["spp"] != native_spp or n["seed"] != SEEDS[0]:
        raise ValueError("unmatched trial")
    neo = trace_costs(e, n, p)
    for i, row in enumerate(p["rows"]):
        with (folders[2] / f"{i}.rgb").open("rb") as fp:
            if hashlib.file_digest(fp, "sha256").hexdigest() != row["sha"]:
                raise ValueError("changed composite")
    refs = [rgb(base / f"128-{k}.png") for k in HALVES]
    test = scores(key, rgb(folders[2] / "0.png"), refs)
    control = scores(key, rgb(base / f"32-{SEEDS[0]}.png"), refs)

    def linear(file):
        return np.fromfile(file, "<f4").reshape(h, w, 3).astype(np.float64)

    ref = sum(linear(base / f"128-{k}.rgb") for k in HALVES) / 2
    return {
        "scene": key,
        "cycles_prefix": cycles_prefix,
        "source": src,
        "tag": tag,
        "post": composite,
        "seed": SEEDS[0],
        "spp": n["spp"],
        "cycles": cycles,
        "neo": neo,
        "geometry": g,
        "cycles_geometry": measured["build_queries"][6:],
        "stats": stats,
        "atlas_bytes": info["atlas_bytes"],
        "programs": len(info["materials"]),
        "lights": len(info["lamps"]),
        "notes": info["notes"],
        "camera": camera,
        "settings": settings,
        "cycles_quality": control,
        "quality": test,
        "first_trial": match(test, control),
        "linear_diagnostic": bias(linear(folders[2] / "0.rgb"), ref),
        "control_diagnostic": bias(linear(base / f"32-{SEEDS[0]}.rgb"), ref),
        "same_quality_speedup": None,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("key", choices=["spring", "junk"])
    ap.add_argument("source")
    ap.add_argument("tag")
    ap.add_argument("composite")
    ap.add_argument("output", type=Path)
    ap.add_argument("--cycles-prefix", default="")
    args = ap.parse_args()
    result = compare(
        args.key, args.source, args.tag, args.composite, args.cycles_prefix
    )
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(
        result["scene"],
        result["first_trial"],
        result["quality"]["split"],
        result["cycles_quality"]["split"],
        result["neo"],
    )
