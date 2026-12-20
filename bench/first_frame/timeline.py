"""Disjoint first PNG ledger for a single launch, never a sum of marginal medians."""
import argparse
import json
import math
from pathlib import Path


def ledger(row, capture):
    end = row.get("first_command_ms", row["file_to_png_ms"])
    s = row["first_stages"]
    ready = capture["capture_ms"]
    geometry = capture["geometry_ready_ms"]
    waiting = s["t_wait"]
    if (not 0 < geometry <= capture["result_ms"] <= capture["preview_join_ms"] <= ready
            or not geometry <= s["t_geometry"] <= s["t_corners"] <= waiting
            or not max(waiting, ready) <= s["t_atlas"] <= s["t_prepare"] <= s["t_render"] < s["t_encode"] < end
            or not math.isclose(end, row["launch_to_png_ms"], abs_tol=.001)):
        raise ValueError("inconsistent monotonic order or PNG clock")
    # The renderer might still be converting corners or submitting a BVH
    # when the last atlas is sent. Only charge what actually sticks out.
    tail = dict(
        geometry_remainder=max(0., waiting-ready),
        atlas_ipc=s["t_atlas"]-max(ready, waiting),
        scene=s["t_prepare"]-s["t_atlas"],
        still_setup=s["t_render"]-s["t_prepare"],
        device_setup_and_release=s["device_wall"]-s["dispatch_wall"]-s["nn_wall"],
        trace_gpu=s["trace_gpu"],
        pacing=s["pace_sleep"],
        dispatch_other=s["dispatch_wall"]-s["trace_gpu"]-s["pace_sleep"],
        denoise_gpu=s["nn_gpu"], readback=s["nn_read"],
        denoise_submit_wait=s["nn_wall"]-s["nn_gpu"]-s["nn_read"],
        film=s["film"], look=s["look"], residual_filter=s.get("residual_filter", 0.),
        png_encode=s["png_encode"], png_write=s["png_write"],
    )
    if "scene_buffers" in s and "bindings" in s:
        other = tail.pop("device_setup_and_release")
        tail.update(scene_buffers=s["scene_buffers"], bindings=s["bindings"],
                    device_other=other-s["scene_buffers"]-s["bindings"])
    if (row.get("fine_bands") or row.get("bounded_bands")) and "pace_inside" in s:
        # One serial command at a time. A gap describes only this queue.
        # Other queues and the CPU can be doing work throughout the gap.
        if not 0 <= s["pace_inside"] <= s["pace_sleep"]:
            raise ValueError("invalid pacing timestamps")
        gap = s["trace_span"] - s["trace_gpu"] - s["pace_inside"]
        tail.update(between_commands=gap, dispatch_edges=tail.pop("dispatch_other")-gap)
    tail["bookkeeping"] = end-ready-sum(tail.values())
    if not all(math.isfinite(v) and v >= -.05 for v in tail.values()):
        raise ValueError(f"invalid time partition {tail}")
    overlap = {}
    if row.get("stream_mesh"):
        if not (0 < s["t_positions"] <= s["t_as_started"] <= s["t_corners"]
                and s["t_positions"] <= s["t_geometry"] and s["early_hit"] == 1):
            raise ValueError("unverified provisional acceleration")
        overlap.update(positions=s["t_positions"], as_submit=s["t_as_started"],
                       export_lead=geometry-s["t_as_started"],
                       build_overlap_upper_bound=min(s["build"], max(0., geometry-s["t_as_started"])))
    return dict(**overlap, png=end, geometry=geometry, capture=ready, tail=end-ready, phases=tail,
                geometry_ipc=s["t_geometry"]-geometry, handoff=capture["result_ms"]-geometry,
                wait_for_pages=capture["preview_join_ms"]-capture["result_ms"],
                scene_patch=ready-capture["preview_join_ms"],
                renderer_wait=max(0., ready-waiting),
                trace_gap=s["trace_span"]-s["trace_gpu"], commands=s["command_count"])


def critical_path(row, capture):
    """Partition one request, including simultaneous chart and Metal work.

    The shared tail runs from the last Blender geometry notification until
    the first of the two sides is ready. Only the slower side owns the rest.
    Include only pauses *inside* the GPU timestamp span in the command gap.
    """
    trial = ledger(row, capture)
    stages = row["first_stages"]
    host = capture["stages"]
    if "pace_inside" not in stages or not (row.get("fine_bands") or row.get("bounded_bands")):
        raise ValueError("critical path requires timed serial commands")
    start, graph = host["graph_begin_ms"], host["graph_eval_ms"]
    ready, waiting = trial["capture"], stages["t_wait"]
    geometry, render = trial["geometry"], stages["t_render"]
    end = trial["png"]
    split = dict(
        file=start, graph=graph, export=geometry-start-graph,
        overlap=min(ready, waiting)-geometry,
        collector=max(0., ready-waiting), renderer=max(0., waiting-ready),
        setup=render-max(ready, waiting), trace=stages["trace_gpu"],
        paced=stages["pace_inside"], unpaced=trial["phases"]["between_commands"],
        remaining=end-render-stages["trace_span"],
    )
    if (not all(math.isfinite(n) and n >= -.05 for n in split.values())
            or not math.isclose(sum(split.values()), end, abs_tol=.001)):
        raise ValueError("invalid first-frame time partition")
    return split


def inspect(folder, tag, *, critical=False):
    row, capture = [json.loads((folder / (tag + name)).read_text()) for name in (".json", "-capture.json")]
    return critical_path(row, capture) if critical else ledger(row, capture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tag", default="first")
    parser.add_argument("--critical", action="store_true", help="partition the full request through PNG")
    args = parser.parse_args()
    print(json.dumps(inspect(args.folder, args.tag, critical=args.critical), indent=2, allow_nan=False))
