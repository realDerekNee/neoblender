"""Prepare a second, explicitly surface-only proxy when fog boxes became opaque.

The point is to exercise visible surface paths, not to simulate the missing
volume node. Never replace a source scene, its pilot data, or its controls.
"""

import shutil
import sys
from pathlib import Path

import product_metal as pm
from product_linear import load
from trace_breakdown import dump
from trace_production_r8 import LOCAL

NAME = "spring-surface"
SCENE = "spring"
PREFIX = "surface_"


def check_hits(d):
    """Independent, double-precision closest-hit diagnostics on the proxy."""
    import numpy as np

    scene = load(d / "scene.json")
    p = np.memmap(d / "geometry.bin", dtype="<f4", mode="r").reshape(-1, 3, 8)[:, :, :3]
    cam = scene["camera"]
    eye = np.asarray(cam["position"])
    v = np.asarray(cam["target"]) - eye
    v = v / np.linalg.norm(v)
    x = np.cross(v, cam["up"])
    y = np.cross(x, v)
    end = np.cumsum([count for _, count in scene["blocks"]])
    a = p[:, 0, :].astype(float)
    e = p[:, 1, :] - a
    f = p[:, 2, :] - a
    n = np.cross(e, f)
    q = eye - a
    t0 = np.sum(q * n, 1)
    u0 = np.cross(q, e)
    v0 = np.cross(f, q)
    hits = []
    for i, j in [(0, 0), (-0.23, 0.05), (0.12, -0.05), (0, 0.1), (0, -0.14)]:
        direction = v + i * x + j * y

        def dot(z, direction=direction):
            return (
                z[:, 0] * direction[0] + z[:, 1] * direction[1] + z[:, 2] * direction[2]
            )

        with np.errstate(all="ignore"):
            den = -dot(n)
            t = t0 / den
            u = dot(u0) / den
            w = dot(v0) / den
            valid = (t > 0) & np.isfinite(t) & (u >= 0) & (w >= 0) & (u + w <= 1)
        ids = np.flatnonzero(valid)
        if not ids.size:
            hits.append([i, j, None, None])
            continue
        hit = ids[np.argmin(t[ids])]
        hits.append(
            [
                i,
                j,
                scene["blocks"][np.searchsorted(end, hit, side="right")][0],
                float(t[hit]),
            ]
        )
    return hits


def build(root):
    d = root / "round153"
    src = LOCAL / SCENE
    dst = LOCAL / NAME
    graph = d / SCENE / "material-links.json"
    links = load(graph)
    audit = load(src / "audit.json")
    scene = load(src / "scene.json")
    reject = {
        k
        for k, v in links.items()
        if v["Volume"]
        and not v["Surface"]
        and "viewport fallback" in audit.get(k, {}).get("approximations", [])
    }
    assert reject and not dst.exists()
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns(
            "r*.raw", "r*.png", "r*.linear", "geometry.bin", "scene.json"
        ),
    )
    offset = 0
    include = []
    exclude = []
    geom = src / "geometry.bin"
    assert geom.stat().st_size == scene["triangles"] * 96
    with geom.open("rb") as inp, (dst / "geometry.bin").open("xb") as out:
        for key, count in scene["blocks"]:
            buf = inp.read(96 * count)
            assert len(buf) == 96 * count
            if key in reject:
                exclude.append([key, count])
            else:
                include.append([key, count])
                out.write(buf)
            offset += count
        assert offset == scene["triangles"] and not inp.read(1)
    assert exclude and include
    scene["blocks"] = include
    scene["triangles"] = sum(n for _, n in include)
    dump(dst / "scene.json", scene)
    info = {
        "excluded": exclude,
        "faces": scene["triangles"],
        "source": pm.digest(src / "scene.json"),
        "graph": pm.digest(graph),
        "before": pm.digest(geom),
        "after": pm.digest(dst / "geometry.bin"),
        "scene": pm.digest(dst / "scene.json"),
        "volume": False,
    }
    dump(d / "surface.json", info)
    dump(d / "first-hit.json", {SCENE: check_hits(src), NAME: check_hits(dst)})
    print(info)


def job(root, record):
    j = record["job"]
    dst = LOCAL / NAME
    info = load(root / "round153/surface.json")
    assert Path(j["out"]) == LOCAL / SCENE and record["scene"] == SCENE
    assert pm.digest(dst / "scene.json") == info["scene"]
    assert pm.digest(LOCAL / SCENE / "scene.json") == info["source"]
    return record | {
        "job": j | {"out": str(dst), "tag": PREFIX + j["tag"]},
        "input": info["scene"],
    }


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
