"""A planar mirror projects the physical outline of a rotated area lamp.

The disk, ellipse and rectangle have equal flux per unit area. Validate
the outline away from pixel-filter edges, and check the integrated area.
Use the production binary in the same guarded slot as other still probes.
"""
import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys

import numpy as np

import cloth_side_probe


def setup(folder, ellipse, diameters, angle):
    cloth_side_probe.scene(folder)
    spec = json.loads((folder / "scene.json").read_text())
    spec["bounces"] = 2
    spec["materials"]["cloth"] = dict(base_color=[1.0] * 3, roughness=0.0, metallic=1, ior=1.5)
    sizes = [d * (math.sqrt(math.pi / 4) if ellipse else 1) for d in diameters]
    spec["lights"][0].update(
        kind=dict(type="area", position=[0, 0, 2.5], target=[0, 0, 0], size=sizes),
        energy=math.prod(sizes),
    )
    spec["profiles"][0].update(axis=[math.cos(angle), math.sin(angle), 0], ellipse=ellipse, mis=True)
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def measure(rgb, ellipse, diameters, angle):
    # The virtual emitter is 5 units from the camera. The horizontal
    # sensor spans 36 mm on a 50 mm lens and the film is square.
    size = rgb.shape[0]
    dx = 5.0 * 36 / 50 / size
    y, x = (np.indices((size, size)) + 0.5 - size / 2) * dx
    a = (x * math.cos(angle) - y * math.sin(angle)) * (2 / diameters[0])
    b = (x * math.sin(angle) + y * math.cos(angle)) * (2 / diameters[1])
    r = np.hypot(a, b) if ellipse else np.maximum(np.abs(a), np.abs(b))
    margin = 4 * dx / min(diameters)
    center = float(rgb[r < 0.4].mean())
    if center <= 0 or not np.isfinite(rgb).all():
        raise ValueError("invalid mirror image")
    inside = float(rgb[r < 1 - margin].mean()) / center
    outside = float(rgb[r > 1 + margin].max()) / center
    area = float(rgb.mean()) * (size * dx) ** 2 / center
    target = math.prod(diameters) * (math.pi / 4 if ellipse else 1)
    return dict(
        center=center, inside=inside, outside=outside, area=area, expected=target,
        passed=abs(inside - 1) < 0.02 and outside < 0.01 and abs(area / target - 1) < 0.02,
    )


def run(folder, exe, launch):
    rows = {}
    for case, shape, dims, angle in [
        ("disk", True, (2.25, 2.25), 0),
        ("ellipse", True, (2.5, 1.2), 0.6),
        ("rectangle", False, (2.5, 1.2), 0.6),
    ]:
        dest = folder / case
        setup(dest, shape, dims, angle)
        job = dict(out=str(dest), name="lamp", height=96, ref=True, probe=True,
                   runs=1, spp=16, seed=42, tag="lamp", profile="scene")
        os.environ.update(NB_DUMP_AOV=str(dest / "probe"), NB_ADAPTIVE="0", NB_RENDER_CORE="1",
                          NB_FILTER_GLOSSY="0", NB_CLAMP_INDIRECT="0", NB_BENCH_STOP_ON_RESET="1")
        status = launch([str(exe), json.dumps(job)], worker_nice=12)
        if status:
            return status
        with (dest / "lamp-0.aov").open("rb") as f:
            assert struct.unpack("<II", f.read(8)) == (96, 96)
            rgb = np.fromfile(f, dtype="<f4").reshape(3, 96, 96, 3)[0]
        rows[case] = measure(rgb, shape, dims, angle)
    (folder / "results.json").write_text(json.dumps(rows, indent=2))
    print(rows)
    return 0 if all(r["passed"] for r in rows.values()) else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    args = parser.parse_args()
    quiet.ALLOWED.add("production")
    sys.exit(run(args.out.resolve(), args.binary, quiet.main))
