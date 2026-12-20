"""Single-quad regression for masked dielectric reflection in the production example.

Run after building the production example. Only writes to a new output directory.
Normal map is flat. A V-shaped scalar displacement tilts the reference normal
towards +X on the left and -X on the right. Both still face the camera.
A point light from +X can only illuminate the left slope. A black environment,
one material and zero secondary bounces isolate the direct BSDF evaluation.
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def scene(folder):
    folder.mkdir(parents=True, exist_ok=False)
    pixels = np.full((32, 32, 4), [128, 128, 255, 255], dtype=np.uint8)
    height = abs((np.arange(32) + 0.5) / 32 - 0.5)
    pixels[:, :, 3] = np.rint((1.055 * height ** (1 / 2.4) - 0.055) * 255)
    Image.fromarray(pixels).save(folder / "map0.png")
    with (folder / "geometry.bin").open("wb") as f:
        for u, v in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]:
            f.write(struct.pack("<8f", 2 * u - 1, 2 * v - 1, 0, 0, 0, 1, u, v))
    spec = {
        "width": 96,
        "height": 96,
        "exposure": 0,
        "bounces": 0,
        "limits": {"bounces": [2, 2, 2], "clamp": [0, 0], "width": 1, "blur": 0},
        "camera": {
            "id": "cam",
            "position": [0, 0, 2.5],
            "target": [0, 0, 0],
            "up": [0, 1, 0],
            "lens_mm": 50,
            "sensor_width_mm": 36,
            "dof_fstop": None,
            "dof_focus_dist": 2.5,
        },
        "shift": [0, 0],
        "lights": [
            {
                "id": "key",
                "kind": {"type": "point", "position": [3, 0, 1.5], "radius": 0.01},
                "energy": 100,
                "color": [1, 1, 1],
            }
        ],
        "profiles": [
            {
                "axis": [1, 0, 0],
                "reach": 0,
                "smooth": False,
                "mis": False,
                "cast_shadow": True,
            }
        ],
        "environment": {"bg_color": [0, 0, 0], "strength": 0},
        "materials": {
            "cloth": {
                "base_color": [0.018] * 3,
                "roughness": 0.84,
                "metallic": 0,
                "ior": 1.45,
                "normal_tile": 0,
                "height_field": [1, 1, 4, 3],
                "displacement_bump": True,
            }
        },
        "blocks": [["cloth", 2]],
    }
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def check(folder):
    with (folder / "cloth-0.aov").open("rb") as f:
        assert struct.unpack("<II", f.read(8)) == (96, 96)
        frame = np.fromfile(f, dtype="<f4").reshape(3, 96, 96, 3)[0]
    lit = float(frame[20:76, 10:39].mean(dtype="d"))
    back = float(frame[20:76, 57:86].mean(dtype="d"))
    ok = np.isfinite(frame).all() and lit > 0.001 and back <= 1e-7
    print(json.dumps({"lit": lit, "masked": back, "passed": bool(ok)}))
    return ok


def main():
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--binary", type=Path, default=Path("target/release/examples/production")
    )
    args = p.parse_args()
    folder = args.out.resolve()
    scene(folder)
    job = {
        "out": str(folder),
        "height": 96,
        "name": "cloth",
        "ref": True,
        "probe": True,
        "runs": 1,
        "spp": 8,
        "seed": 42,
        "tag": "cloth",
        "profile": "scene",
    }
    quiet.ALLOWED.add("production")
    os.environ.update(
        NB_DUMP_AOV=str(folder / "probe"),
        NB_RENDER_CORE="1",
        NB_CLAMP_INDIRECT="0",
        NB_FILTER_GLOSSY="0",
        NB_BENCH_STOP_ON_RESET="1",
        NB_ADAPTIVE="0",
    )
    result = quiet.main([str(args.binary), json.dumps(job)], worker_nice=12)
    if result:
        return result
    return 0 if check(folder) else 1


if __name__ == "__main__":
    raise SystemExit(main())
