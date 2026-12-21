"""Rotate the Generated tangent on a conductor under one oblique point light.

A quarter turn interchanges the GGX axes, a half turn leaves the distribution
unchanged. Use the central pixels of a planar quad and zero indirect bounces
to isolate the light-sampled highlight. Launch under the benchmark FIFO.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
from surface_maps import metal_frame


def scene(folder, turns):
    folder.mkdir(parents=True, exist_ok=False)
    pts = [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]
    a = [[2*u-1, 2*v-1, 0, 0, 0, 1, u, v] for u, v in pts]
    np.asarray(a, dtype="<f4").tofile(folder / "geometry.bin")
    mat = dict(base_color=[0.75]*3, roughness=0.45, metallic=1)
    if turns is not None:
        # The texspace origin lies below this small patch. The resulting
        # unrotated azimuthal tangent is nearly parallel to the X axis.
        mat["metal_frame"] = metal_frame(np.eye(4), [0, -100, 0], [1, 1, 1], 0.8, turns)
    spec = {
        "width": 64, "height": 64, "exposure": 0, "bounces": 0,
        "limits": {"bounces": [2, 2, 2], "clamp": [0, 0], "width": 1, "blur": 0},
        "camera": {
            "id": "cam", "position": [0, 0, 2.5], "target": [0, 0, 0],
            "up": [0, 1, 0], "lens_mm": 90, "sensor_width_mm": 36,
            "dof_fstop": None, "dof_focus_dist": 2.5,
        },
        "shift": [0, 0], "environment": {"bg_color": [0, 0, 0], "strength": 0},
        "lights": [{"id": "key", "kind": {"type": "point", "position": [3, 0, 3], "radius": 0.001},
                    "color": [1, 1, 1], "energy": 100}],
        "profiles": [{"axis": [1, 0, 0], "reach": 0, "smooth": False, "mis": False, "cast_shadow": True}],
        "materials": {"metal": mat}, "blocks": [["metal", 2]],
    }
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def run(root, binary, launch):
    root.mkdir(parents=True, exist_ok=False)
    values = {}
    for name, angle in (("round", None), ("zero", 0), ("quarter", 0.25), ("half", 0.5)):
        directory = root / name
        scene(directory, angle)
        job = dict(out=str(directory), name="metal", height=64, ref=True, probe=True,
                   runs=1, spp=16, seed=301, tag="metal", profile="scene")
        os.environ.update(
            NB_RENDER_CORE="1", NB_DUMP_AOV=str(directory / "probe"), NB_ADAPTIVE="0",
            NB_CLAMP_INDIRECT="0", NB_FILTER_GLOSSY="0", NB_BENCH_STOP_ON_RESET="1",
        )
        code = launch([str(binary), json.dumps(job)], worker_nice=12)
        if code:
            return code
        with (directory / "metal-0.aov").open("rb") as f:
            assert tuple(np.fromfile(f, dtype="<u4", count=2)) == (64, 64)
            rgb = np.fromfile(f, dtype="<f4").reshape(3, 64, 64, 3)[0]
        assert np.isfinite(rgb).all()
        values[name] = float(rgb[28:36, 28:36].mean(dtype="d"))
    valid = (
        0 < values["quarter"] < values["round"] < values["zero"]
        and abs(values["half"] - values["zero"]) < 0.01 * values["zero"]
    )
    result = dict(linear=values, passed=valid)
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print(result)
    return 0 if valid else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    args = parser.parse_args()
    quiet.ALLOWED.add("production")
    sys.exit(run(args.out.resolve(), args.binary, quiet.main))
