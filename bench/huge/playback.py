"""Shared timing boundary for an interactive Spring edit through Render Result."""

import os
import time


def validate_session(job, render, settings, original, configured):
    count = len(job["take"])
    spp = job["upper"] if job["backend"] == "neo" else 32
    if not (
        job["scene"] == "spring"
        and job["backend"] in ("neo", "cycles")
        and job["skeletal"]
        and job["queue"] == "default"
        and not any(k.startswith("CYCLES_CONCURRENT_STATES_") for k in os.environ)
        and not (job["debug"] or job.get("defer_frame") or job.get("stage_trace"))
        and 2 <= count <= 25
        and job["take"] == list(range(count))
        and job["sweep"].split(",") == [f"{spp}:{job['seed']}:1"] * count
        and job["compositor"] == "project"
        and original == configured == ["CPU", "AUTO"]
        and settings["compositor"]
        and settings["backend"] == "GPU"
        and settings["rt"] == "ON"
        and settings["res"] == [2164, 1080]
        and not settings["use_denoising"]
        and not settings["use_adaptive_sampling"]
        and render.use_persistent_data
        and render.threads_mode == "AUTO"
    ):
        raise ValueError("incompatible continuous Spring session")


def render_frame(scene, render, step, frame, live=None):
    # Keep the two clock reads on the same thread and outside both Blender
    # operations. All inner timestamps below are diagnostics only.
    start = time.perf_counter_ns()
    scene.frame_set(frame)
    evaluated = time.perf_counter_ns()
    if live is not None:
        live.prepare(step, frame)
    prepared = time.perf_counter_ns()
    status = render()
    stop = time.perf_counter_ns()
    if status != {"FINISHED"} or scene.frame_current != frame:
        raise ValueError("incomplete Blender render")
    trace = live.verify(step, stop) if live is not None else {}
    return dict(start=start, evaluated=evaluated, prepared=prepared, stop=stop, **trace)


def validate_wall(row, previous_stop=0, *, native):
    stamps = row["wall_ns"]
    keys = ["start", "evaluated", "prepared"]
    if native:
        keys.extend(["film_ready", "delivered"])
    points = [stamps[k] for k in keys + ["stop"]]
    elapsed = (points[-1] - points[0]) / 1e6
    if (
        any(type(t) is not int for t in points)
        or points != sorted(points)
        or points[0] <= previous_stop
        or points[-1] <= points[0]
        or row["ms"] != [elapsed]
        or row["frame_ms"] != (points[1] - points[0]) / 1e6
    ):
        raise ValueError("inconsistent monotonic times")
    return elapsed
