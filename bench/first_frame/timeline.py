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


def inspect(folder, tag):
    row, capture = [json.loads((folder / (tag + name)).read_text()) for name in (".json", "-capture.json")]
    return ledger(row, capture)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tag", default="first")
    args = parser.parse_args()
    print(json.dumps(inspect(args.folder, args.tag), indent=2, allow_nan=False))
