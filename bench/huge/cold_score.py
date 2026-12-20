"""Check first-frame project composition against a measured steady tier."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from native_score import require_project_compositor
from PIL import Image
from run import LIMIT, ROOT, build_time
from score import read


def validate(record, scene, snapshot, timed, post, *, restart=False):
    """Reject stale sources, altered controls and incomplete first-frame runs."""
    if restart:
        from restart import require_restart

        require_restart(record)
    elif record["capture"].get("restored") or record["capture"]["atlas"]["hits"]:
        raise ValueError("a reused export is not an empty first frame")
    setup = record["job"]
    render = record["render"]
    comp = record["post"]
    require_project_compositor({**comp, "args": {"compositor": "project"}})
    require_project_compositor(post)
    if (
        setup["scene"] != scene
        or snapshot["key"] != scene
        or timed["args"]["source"] != snapshot["args"]["tag"]
        or post["args"]["source"] != timed["args"]["tag"]
        or timed["args"]["edits"] is not None
        or post["key"] != scene
        or timed["key"] != scene
        or len({r["sha256"] for r in (record, snapshot, timed, post)}) != 1
        or record["capture"]["stats"] != snapshot["stats"]
        or setup["spp"] != timed["spp"]
        or setup["count"] != 1
        or len(comp["rows"]) != 1
        or not render["metal_rt"]
        or render.get("effective_controls") != timed.get("effective_controls")
        or render.get("timestamps")
        or timed.get("timestamps")
        or render["replay"] is not None
        or render["border"] is not None
        or len(render["ms"]) != 1
        or render["seed"] != 17431
        or any(
            render[k] != timed[k] for k in ("spp", "seed", "width", "height", "device")
        )
        or any(comp[k] != post[k] for k in ("configured", "view", "look", "passes"))
    ):
        raise ValueError("first frame does not match timed tier")
    if (
        record["lock"] != timed["lock"]
        or not 0 < record["footprint"] <= LIMIT
        or not 0 < record["compiler_inclusive_upper"] <= 27 << 30
        or record["bvh_ms"] != build_time(render["intervals"])["bvh_ms"]
        or record["first_ms"] != comp["first_ms"]
    ):
        raise ValueError("resource or clock mismatch")
    if setup.get("parallel_post"):
        start, launch, end = (
            comp[k] for k in ("capture_start", "post_start", "post_done")
        )
        if (
            not setup.get("staged")
            or start != record["capture"]["started_at"]
            or not 0 < start <= launch < end
            or (end - start) * 1000 != record["first_ms"]
            or (end - launch) * 1000 < comp["prep_ms"] + comp["rows"][0]["ms"]
        ):
            raise ValueError("inconsistent parallel clocks")
    export = 1000 * record["capture"]["seconds"]
    if setup.get("early"):
        ready = record["capture"]["published_ms"]
        if not 0 < ready <= export:
            raise ValueError("early handoff outside export window")
        export = ready
    if setup.get("staged"):
        layout = record["capture"]["layout_ms"]
        if (
            not setup.get("early")
            or not render.get("staged")
            or not 0 < layout <= export
        ):
            raise ValueError("invalid pipeline handoff")
        geometry = record["capture"].get("geometry_ms", layout)
        manifest = record["capture"].get("manifest_ms", layout)
        if not layout <= manifest <= geometry <= export:
            raise ValueError("geometry published outside the graph/texture fences")
        # Renderer load includes its wait for the final publication fence.
        # Attribute production after the layout fence overlaps this interval.
        if layout + render["load_ms"] < export:
            raise ValueError("frame submitted before streams were ready")
        export = layout
    times = {
        "export_ms": export,
        "load_ms": render["load_ms"],
        "trace_ms": render["ms"][0],
        "handoff_ms": render["handoff_ms"][0],
        "compose_ms": comp["rows"][0]["ms"],
    }
    times["other_ms"] = record["first_ms"] - sum(times.values())
    if any(not np.isfinite(v) or v < 0 for v in times.values()):
        raise ValueError("inconsistent first-frame intervals")
    return times


def pixels(folder, entry):
    data = (folder / "0.rgb").read_bytes()
    if hashlib.sha256(data).hexdigest() != entry["rows"][0]["sha"]:
        raise ValueError("unexpected film")
    with Image.open(folder / "0.png") as f:
        png = np.array(f.convert("RGB"), dtype=np.int16)
    linear = np.frombuffer(data, dtype="<f4").astype(np.float64)
    if not np.isfinite(linear).all() or linear.size != png.size:
        raise ValueError("incomplete image")
    return linear, png


def compare(scene, tag, timed_tag, *, restart=False):
    path = ROOT / "cold" / tag / scene
    trace = read(ROOT / "r4" / timed_tag / scene)
    source = read(ROOT / "r4" / trace["args"]["source"] / scene)
    dest = ROOT / "r4" / ("c" + timed_tag) / scene
    post = read(dest)
    record = read(path)
    times = validate(record, scene, source, trace, post, restart=restart)
    x, a = pixels(path, record["post"])
    y, b = pixels(dest, post)
    return {
        "tag": tag,
        "trace": timed_tag,
        "spp": trace["spp"],
        "first_ms": record["first_ms"],
        "phases": times,
        "bvh_ms": record["bvh_ms"],
        "metal": record["render"]["metal"],
        "footprint": record["footprint"],
        "compiler_inclusive_upper": record["compiler_inclusive_upper"],
        "linear_pct": 100 * float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        "changed_pixels": int(np.count_nonzero(np.any(a != b, axis=-1))),
        "max_channel": int(np.max(np.abs(a - b))),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--restart", action="store_true", help="require a validated input cache hit"
    )
    p.add_argument("scene", choices=("spring", "junk"))
    p.add_argument("trace")
    p.add_argument("out", type=Path)
    p.add_argument("runs", nargs="+")
    opts = p.parse_args()
    if len(set(opts.runs)) != len(opts.runs):
        p.error("duplicate run")
    records = [
        compare(opts.scene, tag, opts.trace, restart=opts.restart) for tag in opts.runs
    ]
    opts.out.write_text(json.dumps(records, indent=2, allow_nan=False))
