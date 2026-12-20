"""Check three independent opens per route, including both streamed images."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from gate import evaluate
from verify import difference, pixels


def check_route(row, route):
    if (not row.get("direct") or row.get("resident") or row.get("scene_resident")
            or row.get("blender_pool") or row.get("archive") or not row.get("still_only")
            or row.get("runs") != 1 or row.get("seeds") != [row["seed"]]):
        raise ValueError("expected one direct still in a new process")
    stages = row.get("first_stages", row["stages"])
    cold, cached = route == "cold", route == "cached"
    if bool(row.get("cache_hit")) != cached or bool(row.get("variant")) != cold:
        raise ValueError("wrong scene or shader reuse")
    if any(stages.get(k) for k in ("archive_hit", "archive_miss", "bundle_miss")):
        raise ValueError("unexpected local archive or pack miss")
    if bool(row.get("pipeline_pack")) == cold or bool(stages.get("bundle_hit")) == cold:
        raise ValueError("pack consumption does not match the requested route")
    if cold and any(not stages.get(k, 0) > 0 for k in ("library", "pipeline", "denoiser_compile")):
        raise ValueError("missing cold compilation evidence")
    if not cached and not (row.get("pipeline") and row.get("stream_charts")
                           and row.get("refinement") and row.get("mip_size")):
        raise ValueError("missing fresh preview or full refinement")
    if bool(row.get("early_materials")) != (route in ("cold", "distributed")):
        raise ValueError("wrong material scheduling")
    elapsed = row["file_to_png_ms"]
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("invalid wall time")


def compare_opens(neo, cycles, groups):
    tags = [tag for group in groups.values() for tag in group]
    if (len(cycles) != 3 or any(len(v) != 3 for v in groups.values())
            or len(set(tags)) != len(tags)):
        raise ValueError("expected three distinct runs for each route and Cycles")
    report = evaluate(cycles[0], neo, tags, cycles[1:])
    measurements = report["measured"]
    variants, images, launches = set(), {}, set()
    report["routes"] = {}
    for route, group in groups.items():
        values = []
        for tag in group:
            row = json.loads((neo / (tag + ".json")).read_text())
            check_route(row, route)
            if row["tag"] != tag:
                raise ValueError("mismatched tag")
            if route == "cold":
                variants.add(row["variant"])
            if route != "cached":
                capture = json.loads((neo / (tag + "-capture.json")).read_text())
                if (capture["name"] != row["name"] or capture["spp"] != row["spp"]
                        or capture["launch_ns"] in launches
                        or (route == "cold" and capture["launch_ns"] != row["variant"])):
                    raise ValueError("capture reused or inconsistent")
                launches.add(capture["launch_ns"])
            for name in [tag, tag + "-full"] if row.get("refinement") else [tag]:
                m = measurements[name]
                if not m["qualifies"] or m["cold"] != (route == "cold"):
                    raise ValueError(f"quality or cold classification failed for {name}")
                key = m["resolution"], m["spp"]
                image = pixels(neo / (name + ".png"))
                if key in images and difference(images[key], image)[0]:
                    raise ValueError(f"unequal pixels at the same resolution and sample count for {name}")
                images.setdefault(key, image)
            values.append(row["file_to_png_ms"])
        report["routes"][route] = dict(tags=group, runs_ms=values, median_ms=median(values))
    if len(variants) != 3:
        raise ValueError("repeated cold variant")
    for a, b, c in zip(groups["distributed"], groups["on_demand"], groups["cold"]):
        for suffix in ("", "-full"):
            if len({(measurements[t + suffix]["spp"], measurements[t + suffix]["resolution"])
                    for t in (a, b, c)}) != 1:
                raise ValueError("changed settings for the material comparison")
    report["cold_target"] = report["routes"]["cold"]["median_ms"] < 500
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("neo", type=Path)
    p.add_argument("cycles", type=Path, nargs=3)
    for key, prefix in (("cold", "raw"), ("distributed", "packed"), ("on_demand", "prior"), ("cached", "warm")):
        p.add_argument("--" + key, nargs=3, default=[prefix + str(k) for k in (1, 2, 3)])
    args = p.parse_args()
    routes = {k: getattr(args, k) for k in ("cold", "distributed", "on_demand", "cached")}
    print(json.dumps(compare_opens(args.neo, args.cycles, routes), indent=2, allow_nan=False))
