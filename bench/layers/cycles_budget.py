"""Use complete Cycles runs to choose a *new* sample count from clocks alone.

The estimate does not enter quality.py. It can only guide a fresh render.
"""
import argparse
import json
import math
from pathlib import Path
import re
from statistics import median


def measure(path):
    meta = json.loads((path / "reference.json").read_text())
    log = (path / "cycles.log").read_text(errors="replace")
    # Only the unprefixed per-view total. Tile progress uses wall stamps.
    samples = re.findall(r"^ +\| Rendered (\d+) samples in ([.\d]+) seconds\s*$", log, re.M)
    if (not meta["metal_devices"] or meta["adaptive"] or meta["denoise"] or not meta["compositor"]
            or not meta["layers"] or len(samples) != len(meta["layers"])
            or any(int(n) != meta["samples"] for n, _ in samples)):
        raise ValueError(f"incomplete raw Metal control {path}")
    render = sum(float(t) for _, t in samples)
    wall = meta.get("cold_seconds", meta["render_and_save_seconds"])
    if not 0 < render < wall:
        raise ValueError("invalid path timing")
    return dict(samples=meta["samples"], seconds=wall, tracing=render, full_clock="cold_seconds" in meta,
                profile=[meta[k] for k in ("frame", "blender", "size", "layers", "metal_devices")])


def estimate(target, rows):
    if not rows or any(row["profile"] != rows[0]["profile"] for row in rows):
        raise ValueError("different controls")
    # Pool across equal spp controls before differencing the per-layer
    # path tracing times. Per-render setup fluctuates far more than tracing.
    sp = sorted({r["samples"] for r in rows})
    if len(sp) < 2 or target <= 0:
        raise ValueError("need a positive time budget and two different sample counts")
    def clock(count):
        return median(r["tracing"] for r in rows if r["samples"] == count)
    slope = (clock(sp[-1]) - clock(sp[0])) / (sp[-1] - sp[0])
    if not math.isfinite(slope) or slope <= 0.:
        raise ValueError("unusable tracing clocks")
    # The most recent full cold launch is a better estimate of setup on
    # this machine than the older Cycles render-only records.
    latest = next((r for r in reversed(rows) if r["full_clock"]), None)
    offset = (latest["seconds"] - latest["samples"] * slope if latest else
              median(r["seconds"] - r["samples"] * slope for r in rows))
    return dict(target_seconds=target, approx_seconds_per_sample=slope, approx_setup=offset,
                cold_calibration=bool(latest), try_spp=max(1, round((target-offset)/slope)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("neo", type=Path)
    parser.add_argument("controls", type=Path, nargs="+", help="put the latest cold frame last")
    args = parser.parse_args()
    receipt = json.loads((args.neo / "cold.json").read_text())
    if (receipt["engine"], receipt["spp"]) != ("Neo", 16):
        parser.error("target must be a timed 16 spp Neo frame")
    clocks = [measure(path) for path in args.controls]
    print(json.dumps(estimate(receipt["cold_seconds"], clocks), indent=2))
