"""Separate cold frame cost from component timings. All times are seconds."""
import argparse
import json
from pathlib import Path
import re

from quality import csv_file


def laps(log):
    result = {}
    for line in log.splitlines():
        match = re.fullmatch(r"(?:nb|hb): (.*?)\s+([0-9.]+) ms", line)
        if match:
            key, value = match.groups()
            key = key.replace(" ", "_")
            result[key] = result.get(key, 0.) + float(value)/1000
    return result


def breakdown(folder):
    cold = json.loads((folder / "cold.json").read_text())
    graph = json.loads((folder / "graph.json").read_text())
    rows = []
    for index, view in enumerate(graph["layers"]):
        if not view["enabled"]:
            continue
        path = folder / str(index)
        layer = json.loads((path / "time.json").read_text())
        if layer != cold["layers"][len(rows)]:
            raise ValueError("mismatched cold-frame receipt")
        capture = layer["capture"]
        data = capture["export"] or {}
        details = data.get("phase_seconds", {})
        clocks = laps((path / "metal.log").read_text())
        bulk = json.loads((path/"scene.json").read_text()).get("bulk_profile", {}) if data else {}
        # base AS and instance AS are subintervals of upload and GPU render.
        # prepared_scene includes decode_scene. Do not count these twice.
        stages = {k: clocks.get(k, 0.) for k in ("decode_scene", "prepared_scene", "metal_init", "base_AS",
                                                "instance_AS", "upload", "gpu_render", "readback")}
        rows.append(dict(seed=layer["seed"], spp=layer["spp"], layer=view["name"],
                         shared_from=graph["layers"][capture["batch"][0]]["name"],
                         capture=capture["seconds"], trace_save=layer["trace_seconds"],
                         launch_open=data.get("startup_ms", 0.)/1000, **details, **stages,
                         **(data.get("texture_pages") or {}), **bulk))
    total = sum(r["capture"] + r["trace_save"] for r in rows)
    rows.append(dict(layer="frame", seed=cold["seed"], spp=cold["spp"], assembly=cold["assembly_seconds"],
                     cold=cold["cold_seconds"], other=cold["cold_seconds"] - total - cold["assembly_seconds"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    csv_file(args.out, [r for folder in args.folders for r in breakdown(folder)])
