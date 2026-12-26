"""Exercise the native lamp policy in #72's existing instanced example.

Use an empty output path and an existing macOS huge-scenes example binary:

    python3 instanced72.py build probe
    for shot in one limited allowed; do
        /path/to/instanced "probe/$shot" 1 73 1 shot || break
    done
    python3 instanced72.py check probe

No Blender, external assets or Python packages. The fixture targets the
native.json input (not the ordinary CLI). The lamp word stores the first
excluded direct depth in bits 7+, i.e. an inclusive max_bounces plus one.
"""

import argparse
import json
import math
from pathlib import Path
import struct


CASES = (("one", 1, 0), ("limited", 2, 0), ("allowed", 2, 1))
SIDE = 8


def mirror(center, normal, tangent):
    x, y, z = normal
    u, v, w = tangent
    bitangent = (y * w - z * v, z * u - x * w, x * v - y * u)
    for s, t in ((-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)):
        point = [c + (s * a + t * b) / 2 for c, a, b in zip(center, tangent, bitangent)]
        yield struct.pack("<8f", *point, *normal, (s + 1) / 2, (t + 1) / 2)


def build(path, reflections, max_bounces):
    path.mkdir(parents=True)
    q = math.sqrt(0.5)
    if reflections == 1:
        # +Y -> +Z
        vertices = list(mirror((0, 0, 0), (0, -q, q), (1, 0, 0)))
        lamp_x = 0
    else:
        # +Y -> +X -> +Z
        vertices = list(mirror((0, 0, 0), (q, -q, 0), (0, 0, 1)))
        vertices.extend(mirror((2, 0, 0), (-q, 0, q), (0, 1, 0)))
        lamp_x = 2

    axes = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    slots = [0] * 28
    slots[0] = slots[1] = slots[4] = slots[7] = 1
    material = {
        "name": "perfect white glossy", "channels": [],
        "node_instance": [*axes, [0]*4, [1, 1, 1, 0], [1]*4, [0]*4, [0]*4, *axes],
        "node_graph": {
            "version": 2,
            "ops": [["constant", 0, [], [[0]*4]], ["constant", 0, [], [[1]*4]]],
            "leaves": [[2, 0, slots]],
        },
    }
    # Black world. An area of 4 with power 4*pi gives unit radiance.
    flags = 62 | ((max_bounces + 1) << 7)
    spec = {
        "width": SIDE, "height": SIDE, "basis": "catmull_rom",
        "camera": [
            [0, -2, 0, 0.01], [0, 1, 0, 3], [1, 0, 0, 0], [0, 0, 1, 100],
            [-0.025, -0.025, 0.025, 0.025], [0]*4, [4]*4, [8, 0, 0, 1.5],
            [0, 0, 1, 1], [10, 0, 1, 0],
        ],
        "light_tree": True,
        "lamps": [[[lamp_x, 0, 2, 0], [1, 0, 0, 2], [0, 1, 0, 2],
                   [0, 0, -1, 1], [4 * math.pi]*3 + [flags], [1]*4]],
        "materials": [material],
        "assets": [{"base": 0, "count": len(vertices)//3, "stride": 0, "channel": 0, "mat": 0}],
        "stats": {"corners": len(vertices), "points": 0, "placements": 1, "extra": 0, "strands": 0},
    }
    (path / "native.json").write_text(json.dumps(spec, indent=2) + "\n")
    (path / "corners.bin").write_bytes(b"".join(vertices))
    (path / "instances.bin").write_bytes(
        struct.pack("<16f", 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 63, 0.5, 0)
    )
    for name in ("channels", "points", "arcs", "roots"):
        (path / (name + ".bin")).write_bytes(b"")


def check(path):
    data = (path / "shot-0.film").read_bytes()
    if len(data) != SIDE * SIDE * 48:
        raise ValueError(f"{path}: expected an 8x8 raw film with 12 floats per pixel")
    rgb = [v for row in struct.iter_unpack("<12f", data) for v in row[:3]]
    if not all(map(math.isfinite, rgb)):
        raise ValueError(f"{path}: nonfinite RGB")
    print(f"{path.name:8} mean {sum(rgb)/len(rgb):.8f} range {min(rgb):.8f}..{max(rgb):.8f}")
    return rgb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        for name, count, limit in CASES:
            build(args.root / name, count, limit)
    else:
        films = {name: check(args.root / name) for name, _, _ in CASES}
        for name in ("one", "allowed"):
            if max(abs(v - 1) for v in films[name]) > 0.01:
                raise SystemExit(f"invalid control {name}: expected a white mirror reflection")
        if max(map(abs, films["limited"])) > 1e-5:
            raise SystemExit("FAIL: lamp with max_bounces=0 still lights the second mirror")
        print("PASS: one and allowed are white, limited is black")
