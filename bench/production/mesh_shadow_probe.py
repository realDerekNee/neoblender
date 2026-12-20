"""Check translation invariance and real occlusion for a nearby emissive quad.

From the checkout, run this with a new output directory and the release
production example. The camera and both quads move together along Z. A
third run interposes an opaque screen across the path to the sampled light.
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np


def scene(folder, z, blocked):
    folder.mkdir(parents=True, exist_ok=False)
    blocks = []
    with (folder / "geometry.bin").open("wb") as f:

        def panel(name, left, right, half_height, height):
            blocks.append([name, 2])
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]:
                x = left + u * (right - left)
                y = (2 * v - 1) * half_height
                f.write(struct.pack("<8f", x, y, z + height, 0, 0, 1, u, v))

        panel("wall", -1, 1, 1, 0)
        panel("lamp", 0.38, 0.52, 0.09, 0.32)
        if blocked:
            panel("wall", 0.12, 0.36, 0.16, 0.16)

    wall = {"base_color": [0.8] * 3, "roughness": 1, "metallic": 0, "ior": 1.45}
    spec = {
        "width": 96,
        "height": 96,
        "exposure": 0,
        "bounces": 0,
        "limits": {"bounces": [2, 2, 2], "clamp": [0, 0], "width": 1, "blur": 0},
        "camera": {
            "id": "cam",
            "position": [0, 0, z + 1],
            "target": [0, 0, z],
            "up": [0, 1, 0],
            "lens_mm": 50,
            "sensor_width_mm": 36,
            "dof_fstop": None,
            "dof_focus_dist": 1,
        },
        "shift": [0, 0],
        "lights": [],
        "profiles": [],
        "environment": {"bg_color": [0, 0, 0], "strength": 0},
        "materials": {
            "wall": wall,
            "lamp": dict(wall, emission=[1, 1, 1], emission_strength=3),
        },
        "blocks": blocks,
    }
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def measure(folder):
    with (folder / "shadow-0.aov").open("rb") as f:
        assert struct.unpack("<II", f.read(8)) == (96, 96)
        frame = np.fromfile(f, dtype="<f4").reshape(3, 96, 96, 3)[0]
    assert np.isfinite(frame).all()
    return float(frame[36:60, 36:60].mean(dtype="d"))


def job(folder):
    return {
        "out": str(folder),
        "height": 96,
        "name": "shadow",
        "ref": True,
        "probe": True,
        "runs": 1,
        "spp": 32,
        "seed": 42,
        "tag": "shadow",
        "profile": "scene",
    }


def run(folder, binary, launch):
    values = {}
    for name, z, blocked in (("near", 0, False), ("moved", 6, False), ("blocked", 6, True)):
        out = folder / name
        scene(out, z, blocked)
        os.environ["NB_DUMP_AOV"] = str(out / "probe")
        result = launch([str(binary), json.dumps(job(out))], worker_nice=12)
        if result:
            return result
        values[name] = measure(out)

    ref = values["near"]
    passed = (
        ref > 0.001
        and abs(values["moved"] - ref) < 0.005 * ref
        and values["blocked"] < 1e-7
    )
    report = json.dumps(dict(values, passed=passed))
    print(report)
    (folder / "results.json").write_text(report + "\n")
    return 0 if passed else 1


def main():
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    args = p.parse_args()
    quiet.ALLOWED.add("production")
    os.environ.update(NB_RENDER_CORE="1", NB_BENCH_STOP_ON_RESET="1", NB_ADAPTIVE="0")
    return run(args.out.resolve(), args.binary, quiet.main)


if __name__ == "__main__":
    raise SystemExit(main())
