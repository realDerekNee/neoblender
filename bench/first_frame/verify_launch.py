"""Offline verification of the installed and cold-start three-trial groups."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

from compare_new import check_hosts, check_geometry, check_settings, verify_grid_schedule, load
from gate import evaluate
from verify import difference, pixels
from verify_round import check_cold


def same(x, y):
    if not math.isclose(x, y, rel_tol=0, abs_tol=.002):
        raise ValueError(f"invalid launch total {x} vs {y}")


def verify(root, name, *, hosts=True):
    seen, configs, variants = set(), set(), set()
    images, timings, scores = {}, {}, {}
    cycles = [root / f"cycles{i}" / name for i in (1, 2, 3)]
    stocks = [root / f"cycles-stock{i}" / name for i in (1, 2, 3)]
    for tier in ["cycles", "cycles-stock", "compile", "shipped"] + (["hosts"] if hosts else []):
        times = []
        full = []
        for i in range(1, 4):
            path = root / (tier + str(i)) / name
            meta = load(path / "launch.json")
            stamp, config = meta["launch_ns"], meta["user_config"]
            if (stamp in seen or config in configs or meta["tier"] != tier or stamp <= 0
                    or not 0 < meta["total_ms"] < math.inf):
                raise ValueError("duplicate or invalid measurement")
            seen.add(stamp)
            configs.add(config)
            if tier.startswith("cycles"):
                c = load(path / "cycles.json")
                if (c["name"] != name or c["launch_ns"] != stamp or c["config"].rstrip("/") != config
                        or not (stamp < c["file_open_ns"] < c["script_ns"] <= c["button_ns"] < c["saved_ns"])
                        or c["archives_disabled"] != (tier == "cycles") or not c["fresh_process"]
                        or c["seeds"] != [42] or c["spp"] != 4 or not c["device"] or not c["denoise"]):
                    raise ValueError("expected a new Blender process and matching Cycles settings")
                same(meta["total_ms"], (c["saved_ns"]-stamp)/1e6)
                same(meta["total_ms"], c["file_to_png_ms"])
            else:
                tag = "first" if tier == "hosts" else "neo"
                row = load(path / (tag + ".json"))
                cap = load(path / (tag + "-capture.json"))
                verify_grid_schedule(row)
                check_settings(load(path / "scene.json"), load(cycles[i-1] / "cycles.json"))
                stages = row["first_stages"]
                if (not row["refinement"] or not row["still_only"] or row["height"] != 360
                        or row["name"] != name or row.get("cache_hit") or row.get("archive")
                        or row.get("scene_resident") or stages.get("bundle_miss")
                        or row["seeds"] != [42] or row["edits"]):
                    raise ValueError("unexpected cold render")
                if tier == "hosts":
                    elapsed = check_hosts(row, "neo", False)
                    if name == "monster" and row["spp"] == 13:
                        for timing in (stages, row["refinement_stages"]):
                            if timing["grids_per_command"] != 4 or timing["command_count"] != 39:
                                raise ValueError("expected three bounded commands per Monster sample")
                    check_geometry(row, cap, elapsed)
                    if not stamp == row["launch_ns"] <= row["host_begin_ns"] < row["prepared_ns"]:
                        raise ValueError("unaccounted host launch")
                    startup = (row["request_ns"] - stamp)/1e6
                    same(row["process_to_png_ms"], startup+elapsed)
                    same(meta["total_ms"], row["process_to_png_ms"])
                    same(row["process_to_full_ms"], startup+row["refinement"]["file_to_full_ms"])
                    full.append(row["process_to_full_ms"])
                else:
                    if (not row["fresh_process"] or cap["launch_ns"] != stamp or row.get("blender_pool")
                            or not 0 < cap["stages"]["blender_start_ms"] < cap["capture_ms"] < row["file_to_png_ms"]
                            or (name == "monster" and (row["group_bands"] or stages["grids_per_command"] != 1))):
                        raise ValueError("unexpected single-launch configuration")
                    same(meta["total_ms"], row["file_to_png_ms"])
                    full.append(row["refinement"]["file_to_full_ms"])
                if tier == "compile":
                    check_cold(row, cap, variants)
                elif (not row["pipeline_pack"] or not meta["pack"] or stages.get("bundle_hit") != (2 if tier == "hosts" else 1)
                      or row.get("variant") or stages.get("archive_hit")):
                    raise ValueError("unverified shipped pipeline")
                if full[-1] <= meta["total_ms"]:
                    raise ValueError("missing HD upgrade")
                for suffix in ("", "-full"):
                    image = pixels(path / f"{tag}{suffix}.png")
                    group = ("hosts" if tier == "hosts" else "single", suffix)
                    if difference(image, images.setdefault(group, image))[0]:
                        raise ValueError("pixels changed between launches")
                control = cycles if tier == "compile" else stocks
                q = evaluate(control[0], path, [tag], control[1:])
                if len(q["measured"]) != 2 or not all(v["qualifies"] for v in q["measured"].values()):
                    raise ValueError(f"quality gate failed in {path}")
                scores[tier+str(i)] = q
            times.append(meta["total_ms"])
        timings[tier] = dict(times=times, median_ms=median(times))
        if full:
            timings[tier].update(full=full, median_full_ms=median(full))
    return dict(timings=timings, quality=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    data = {name: verify(args.root, name) for name in ("classroom", "monster")}
    for scene, info in data.items():
        for tier, t in info["timings"].items():
            print(scene, tier, [round(x, 2) for x in t["times"]], round(t["median_ms"], 2))
    if args.save:
        args.save.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
