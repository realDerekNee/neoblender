"""Encode orthogonal area-light roll exactly for the position/target/size-only reader."""

import json
import shutil
from pathlib import Path

import numpy as np


def encode(spec):
    records = []
    for light, profile in zip(spec["lights"], spec["profiles"], strict=True):
        rect = light["kind"]
        if rect["type"] != "area":
            continue
        f = np.array(rect["target"], dtype=float) - rect["position"]
        if not np.all(np.isfinite(f)) or np.linalg.norm(f) < 1.0e-8:
            raise ValueError("invalid light direction")
        f /= np.linalg.norm(f)
        up = [0, 0, 1]
        if abs(f[2]) > 0.999:
            up = [0, 1, 0] if abs(f[1]) < 0.9 else [1, 0, 0]
        u = np.cross(f, up)
        u /= np.linalg.norm(u)
        x = np.array(profile["axis"])
        if (
            not np.isfinite(x).all()
            or not abs(x @ f) < 1.0e-5
            or abs(np.linalg.norm(x) - 1) > 1.0e-5
        ):
            raise ValueError("invalid Blender area light axis")
        cosine = abs(float(x @ u))
        if cosine < 1.0e-5:
            rect["size"].reverse()
            profile["axis"] = u.tolist()
        elif 1 - cosine > 1.0e-9:
            raise ValueError("oblique area light requires full tangent support")
        records.append(
            {
                "name": light["id"],
                "abs_cos": cosine,
                "swap": cosine < 1.0e-5,
                "size": rect["size"],
            }
        )
    return records


def snapshot(path: Path):
    dest = path.with_name(path.name + "-oriented")
    spec = json.loads((path / "scene.json").read_text())
    changes = encode(spec)
    print(changes, flush=True)
    if not dest.exists():
        shutil.copytree(
            path,
            dest,
            ignore=shutil.ignore_patterns("scene.json"),
            copy_function=lambda a, b: Path(b).symlink_to(Path(a).resolve()),
        )
    (dest / "scene.json").write_text(json.dumps(spec))
    (dest / "axes.json").write_text(json.dumps(changes, indent=2))
    return dest
