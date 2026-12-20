"""Check the smooth-normal boundary of a resolved tangent-space map.

Four coplanar strips use the same normal texture. The first two strips
face away from a grazing lamp before applying the map. They must remain
dark, even when softening is disabled. The other two strips share an
upward normal and isolate the optional GGX smoothing term.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

import cloth_side_probe


def scene(folder):
    cloth_side_probe.scene(folder)
    spec = json.loads((folder / "scene.json").read_text())
    spec["materials"].clear()
    spec["blocks"].clear()
    Image.new("RGB", (8, 8), (230, 128, 204)).save(folder / "map0.png")
    with (folder / "geometry.bin").open("wb") as f:
        for i, name in enumerate(("rear", "rear_hard", "soft", "hard")):
            nx, nz = (-0.6, 0.8) if i < 2 else (0, 1)
            spec["materials"][name] = dict(
                base_color=[0.8] * 3,
                metallic=0,
                roughness=0.6,
                ior=1,
                normal_tile=0,
                data_normal=True,
                use_bump_map_correction=not name.endswith("hard"),
            )
            spec["blocks"].append([name, 2])
            for u, v in [(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]:
                f.write(struct.pack("<8f", 2 * u - 1, (i + v) * 0.5 - 1, 0, nx, 0, nz, u, v))
    (folder / "scene.json").write_text(json.dumps(spec, indent=2))


def run(folder, binary, launch):
    scene(folder)
    job = dict(
        out=str(folder), name="normal", height=96, ref=True, probe=True,
        runs=1, spp=8, seed=42, tag="normal", profile="scene",
    )
    os.environ.update(
        NB_RENDER_CORE="1", NB_DUMP_AOV=str(folder / "probe"), NB_ADAPTIVE="0",
        NB_CLAMP_INDIRECT="0", NB_FILTER_GLOSSY="0", NB_BENCH_STOP_ON_RESET="1",
    )
    result = launch([str(binary), json.dumps(job)], worker_nice=12)
    if result:
        return result
    rows = []
    for i in range(job["runs"]):
        with (folder / f"normal-{i}.aov").open("rb") as f:
            assert struct.unpack("<II", f.read(8)) == (96, 96)
            rgb = np.fromfile(f, dtype="<f4").reshape(3, 96, 96, 3)[0]
        assert np.isfinite(rgb).all()
        # Camera looks along -Z. Compare identical X coordinates on each strip.
        hard, soft, rear_hard, rear = (
            float(rgb[y - 5:y + 5, 42:54].mean(dtype="d")) for y in (9, 35, 61, 87)
        )
        passed = max(abs(rear), abs(rear_hard)) < 1e-7 and 0.001 < soft < hard
        rows.append(dict(hard=hard, soft=soft, rear=rear, rear_hard=rear_hard, passed=passed))
    (folder / "results.json").write_text(json.dumps(rows, indent=2))
    print(rows)
    return 0 if all(v["passed"] for v in rows) else 1


if __name__ == "__main__":
    sys.path.insert(0, str(Path("bench/core").resolve()))
    import quiet

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path, default=Path("target/release/examples/production"))
    args = p.parse_args()
    quiet.ALLOWED.add("production")
    sys.exit(run(args.out.resolve(), args.binary, quiet.main))
