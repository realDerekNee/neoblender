"""Check transport through a gap smaller than the generic numerical offset.

A closed translucent slab and a matte box see a uniform sky. Lowering the
box by half a millimeter should not significantly alter the center of the
slab. A black backing isolates light that never visits the gap. Run inside
the benchmark FIFO after building the production example.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

SIZE = 64
GAPS = {"near": 4e-6, "far": 5e-4}


def box(r, bottom, top):
    vertices = []
    for axis in range(3):
        for sign in (1, -1):
            normal = np.eye(3)[axis] * sign
            axes = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
            a = axes[(axis + 1) % 3]
            b = axes[(axis + 2) % 3] * sign
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]:
                x, y, z = normal + a * (2 * u - 1) + b * (2 * v - 1)
                vertices.append([x * r, y * r, top if z > 0 else bottom, *normal, u, v])
    return np.asarray(vertices, dtype="<f4")


def scene(folder, gap, backing):
    folder.mkdir(parents=True, exist_ok=False)
    slab = box(4, 0, 0.03)
    floor = box(8, -0.2, -gap)
    np.concatenate([slab, floor]).tofile(folder / "geometry.bin")
    spec = {
        "width": SIZE, "height": SIZE, "exposure": 0, "bounces": 9,
        "limits": {"bounces": [8, 8, 8], "clamp": [0, 0], "width": 1, "blur": 0},
        "camera": {
            "id": "cam", "position": [0, 0, 2.5], "target": [0, 0, 0],
            "up": [0, 1, 0], "lens_mm": 50, "sensor_width_mm": 36,
            "dof_fstop": None, "dof_focus_dist": 2.5,
        },
        "near": 0.01, "shift": [0, 0], "lights": [], "profiles": [], "portals": [],
        "environment": {"bg_color": [1, 1, 1], "strength": 1},
        "materials": {
            "slab": {
                "base_color": [0.7, 0.55, 0.45], "ior": 1.3, "roughness": 0.3,
                "subsurface_weight": 1, "subsurface_radius": [2.5, 0.45, 0.2],
                "refract_entry": True,
            },
            "floor": {"base_color": [backing] * 3, "roughness": 1, "ior": 1},
        },
        "blocks": [["slab", 12], ["floor", 12]],
    }
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def measure(path):
    with path.open("rb") as f:
        assert tuple(np.fromfile(f, dtype="<u4", count=2)) == (SIZE, SIZE)
        rgb = np.fromfile(f, dtype="<f4").reshape(3, SIZE, SIZE, 3)[0]
    assert np.isfinite(rgb).all()
    return rgb.mean(axis=(0, 1), dtype="d")


def compare(samples):
    wall = samples["white_far"] - samples["black_far"]
    close = samples["white_near"] - samples["black_near"]
    drift = abs(samples["black_near"] - samples["black_far"])
    passed = wall[0] > 0.08 and abs(close[0] - wall[0]) < 0.02 * wall[0] and drift.max() < 0.004
    return dict(far=wall.tolist(), near=close.tolist(), black_error=drift.tolist(), passed=bool(passed))


def run(root, binary, launch):
    root.mkdir(parents=True, exist_ok=False)
    samples = {}
    for color, albedo in (("black", 0), ("white", 0.8)):
        for name, gap in GAPS.items():
            tag = f"{color}_{name}"
            folder = root / tag
            scene(folder, gap, albedo)
            job = dict(out=str(folder), name="gap", height=SIZE, ref=True, probe=True,
                       runs=2, spp=256, seed=107, tag="gap", profile="scene")
            os.environ.update(
                NB_RENDER_CORE="1", NB_DUMP_AOV=str(folder / "probe"), NB_ADAPTIVE="0",
                NB_CLAMP_INDIRECT="0", NB_FILTER_GLOSSY="0", NB_BENCH_STOP_ON_RESET="1",
            )
            code = launch([str(binary), json.dumps(job)], worker_nice=12)
            if code:
                return code
            samples[tag] = np.mean([measure(folder / f"gap-{i}.aov") for i in range(2)], axis=0)
    result = compare(samples)
    result["linear"] = {k: v.tolist() for k, v in samples.items()}
    (root / "results.json").write_text(json.dumps(result, indent=2))
    print(result)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    args = parser.parse_args()
    quiet.ALLOWED.add("production")
    sys.exit(run(args.out.resolve(), args.binary, quiet.main))
