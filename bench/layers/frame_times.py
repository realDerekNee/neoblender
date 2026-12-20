"""Collect independent cold wall, setup, trace, and output clocks. Never sum nested timers."""
import json
import re
from pathlib import Path

from cold_times import laps
from cycles_budget import measure
from quality import csv_file

# Indices in NBF3/4. Color and the two guides precede the 23 transport planes.
PLANES = ("raw albedo guide environment emission diffuse_direct diffuse_indirect glossy_direct "
          "glossy_indirect transmission_direct transmission_indirect volume_direct volume_indirect "
          "diffuse_color glossy_color transmission_color normal position mask z_and_ids vector_xyz "
          "vector_w_and_guides shadow denoising_specular catcher_received catcher_unoccluded").split()


def read(path):
    return json.loads(path.read_text())


def native_layer(log, wall, tail):
    data = laps(log)
    kernels = re.findall(r"^hb: gpu kernel\s+([\d.]+) ms \(", log, re.M)
    if len(kernels) != 1 or "Metal retry" in log:
        raise ValueError("expected one complete GPU layer")
    kernel = float(kernels[0]) / 1e3
    r = re.findall("^NB_LAYER_SECONDS (.*)$", log, re.M)
    if len(r) > 1:
        raise ValueError("multiple film clocks")
    fields = json.loads(r[0]) if r else {}
    planes = fields.get("plane_seconds", [])
    if fields and (len(planes) < len(PLANES) or sum(planes) > fields["film_write"] + 1e-5):
        raise ValueError("invalid native output time")
    if not 0 < kernel <= data["gpu_render"] + .01 or wall < data["gpu_render"] - .01:
        raise ValueError("inconsistent GPU times")
    # gpu_render includes upload of texture pages, instance AS, PSO, and tracing.
    # Decompose it once. AS timestamps, render_wall, and individual plane clocks
    # are optional diagnostics, never added into the total a second time.
    split = dict(kernel=kernel, setup_scene=data["prepared_scene"], metal_init=data["metal_init"],
                 upload=data["upload"], readback=data["readback"],
                 pipeline=data.get("pipeline"), trace_wall=data.get("fused_trace"),
                 layer_inputs=fields.get("layer_inputs"), film_write=fields.get("film_write"),
                 archive_tail=tail)
    exclusive = ["setup_scene", "metal_init", "upload", "readback", "pipeline",
                 "trace_wall", "layer_inputs", "film_write", "archive_tail"]
    if fields:
        split["other"] = wall - sum(split[k] for k in exclusive)
        if split["other"] < -.01:
            raise ValueError("double counted native stage")
    split.update(trace_save=wall, gpu_render=data["gpu_render"], as_instances=data["instance_AS"],
                 gpu_render_minus_kernel=data["gpu_render"]-kernel)
    return split, planes


def native(folder):
    cold = read(folder / "cold.json")
    graph = read(folder / "graph.json")
    layers = [(i, r["name"]) for i, r in enumerate(graph["layers"]) if r["enabled"]]
    detail, planes = [], []
    if len(set(r["renderer_sha256"] for r in cold["layers"])) != 1:
        raise ValueError("renderer changed")
    for (i, name), rec in zip(layers, cold["layers"], strict=True):
        d = folder / str(i)
        if (rec != read(d/"time.json") or rec["spp"] != cold["spp"] or rec["seed"] != cold["seed"]
                or rec["capture"]["job"]["view_layer"] != name):
            raise ValueError("invalid layer receipt")
        row, times = native_layer((d/"metal.log").read_text(), rec["trace_seconds"], rec.get("archive_tail_seconds"))
        detail.append(dict(layer=name, **row, capture=rec["capture"]["seconds"]))
        for j, seconds in enumerate(times):
            plane = PLANES[j] if j < len(PLANES) else f"matte_{j-len(PLANES)}"
            planes.append(dict(layer=name, task="check_and_write_nbf", plane=plane, seconds=seconds))
    output = dict(cold.get("output", {}))
    for name, seconds in output.pop("pack_passes", {}).items():
        planes.append(dict(layer=name.partition(".")[0], task="pack_exr", plane=name, seconds=seconds))
    output.pop("develop_layers", None)
    total = {k: sum(r[k] for r in detail) for k in detail[0]
             if k != "layer" and all(r[k] is not None for r in detail)}
    total.update(assembly=cold["assembly_seconds"], total=cold["cold_seconds"], **output)
    total["teardown"] = total["total"]-total["capture"]-total["trace_save"]-total["assembly"]
    if total["teardown"] < -.01 or sum(output.values()) > total["assembly"] + .01:
        raise ValueError("invalid frame accounting")
    return total, detail, planes


def cycles(folder):
    info = measure(folder)
    meta = read(folder / "reference.json")
    log = (folder/"cycles.log").read_text(errors="replace")
    sync = [float(t) for t in re.findall(r"Total time spent synchronizing data: ([\d.]+)", log)]
    samples = [float(t) for t in re.findall(r"^ +\| Rendered \d+ samples in ([.\d]+) seconds\s*$", log, re.M)]
    views = [dict(layer=name, sync=a, trace_wall=b)
             for name, a, b in zip(meta["layers"], sync, samples, strict=True)]
    partial = meta["render_and_save_seconds"]
    if not 0 < sum(sync) + info["tracing"] <= partial + .01:
        raise ValueError("invalid Cycles timing")
    return dict(total=meta.get("cold_seconds"), render_and_save=partial, sync=sum(sync),
                trace_wall=info["tracing"]), views, []


def export(root, jobs):
    totals, layers, channels = [], [], []
    for name, folder in jobs:
        is_neo = (folder / "cold.json").exists()
        meta = read(folder / ("cold.json" if is_neo else "reference.json"))
        frame, rows, plane = (native if is_neo else cycles)(folder)
        common = dict(job=name, engine="Neo" if is_neo else "Cycles", seed=meta["seed"],
                      spp=meta["spp" if is_neo else "samples"])
        totals.append(dict(**common, **frame))
        layers.extend(dict(**common, **r) for r in rows)
        channels.extend(dict(**common, **r) for r in plane)
    root.mkdir(parents=True, exist_ok=True)
    for key, records in (("clocks", totals), ("layers", layers), ("channels", channels)):
        if records:
            csv_file(root / f"{key}.csv", records)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("jobs", nargs="+", metavar="label=directory")
    a = p.parse_args()
    export(a.out, [(k, Path(v)) for k, v in (item.split("=", 1) for item in a.jobs)])
