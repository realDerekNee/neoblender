"""Independent primary visibility from exact input boxes and double precision slab tests."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from audit import ROOT, halves, isolated


def flagged():
    n = sum(halves(ROOT / "r2check/night/neo", "n", "rgb")) / 2
    c = sum(halves(ROOT / "r2ref/night/cycles", "c", "rgb")) / 2
    return np.argwhere(isolated(n) & ~isolated(c))[:, ::-1]


def load_boxes(folder, assets):
    # Require the exact 12 triangles of each input box, including both end caps.
    indices = []
    for a, b, c, d in (
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        *((i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)),
    ):
        indices.extend((a, b, c, a, c, d))
    corners = np.array(
        [
            (0, 0, 0),
            (1, 0, 0),
            (1, 1, 0),
            (0, 1, 0),
            (0, 0, 1),
            (1, 0, 1),
            (1, 1, 1),
            (0, 1, 1),
        ],
        bool,
    )
    for i, item in enumerate(assets):
        with (folder / f"{i}.bin").open("rb") as f:
            xyz = (
                np.fromfile(f, "<f4", item["verts"] * 3).reshape(-1, 8, 3).astype(float)
            )
            tri = np.fromfile(f, "<u4").reshape(-1, 36)
        lo, hi = xyz[:, 0, :], xyz[:, 6, :]
        if (
            tri.size != 3 * item["faces"]
            or not (hi > lo).all()
            or not np.array_equal(
                xyz, np.where(corners, hi[:, None, :], lo[:, None, :])
            )
            or not np.array_equal(tri, np.arange(len(xyz))[:, None] * 8 + indices)
        ):
            raise ValueError("unexpected geometry")
        yield (
            i,
            np.array(item["offsets"], float),
            lo,
            hi,
            np.mean(item.get("emission", [0, 0, 0])),
        )


def frame(scene):
    eye = np.array(scene["eye"], float)

    def unit(v):
        return v / np.linalg.norm(v)

    z = unit(scene["target"] - eye)
    x = unit(np.cross(z, scene.get("up", [0, 0, 1])))
    return eye, x, np.cross(x, z), z * scene["lens"] * 1920 / 36


def candidates(folder, scene, pixels):
    # Four exact side planes through the corners of the pixel. Test the most
    # positive vertex on each plane, so that intersecting boxes are never culled.
    eye, x, y, z = frame(scene)
    directions = z + (pixels[:, 0:1] + 0.5 - 960) * x - (pixels[:, 1:2] + 0.5 - 540) * y
    planes = np.stack(
        [
            np.cross(directions, x),
            -np.cross(directions, x),
            np.cross(directions, y),
            -np.cross(directions, y),
        ],
        1,
    )
    planes += 0.5 * z / np.linalg.norm(z)
    out = [[] for _ in pixels]

    def visible(p, lo, hi):
        mid = (hi + lo) * 0.5
        ext = (hi - lo) * 0.5
        return ((mid @ p.T + ext @ np.abs(p).T) >= -1e-7).all(1)

    for i, ofs, lo, hi, value in load_boxes(folder, scene["assets"]):
        ofs -= eye
        a = lo.min(0) + ofs
        b = hi.max(0) + ofs
        for dest, p in zip(out, planes):
            j = ofs[visible(p, a, b)]
            if not len(j):
                continue
            u = (j[:, None, :] + lo).reshape(-1, 3)
            v = (j[:, None, :] + hi).reshape(-1, 3)
            ok = visible(p, u, v)
            if ok.any():
                dest.append(
                    np.column_stack(
                        (u[ok], v[ok], np.full(ok.sum(), i), np.full(ok.sum(), value))
                    )
                )
    return [np.concatenate(a) for a in out]


def integrate(boxes, cam, pixel, side):
    _, x, y, z = cam
    sub = (np.arange(side) + 0.5) / side
    rays = (
        z
        + (pixel[0] - 960 + sub[:, None]) * x
        - (pixel[1] - 540 + sub[:, None, None]) * y
    )
    inv = 1.0 / rays
    depth = np.full((side, side), 10000.0 / np.linalg.norm(z))
    ids = np.zeros_like(depth, dtype=int)
    low = 0.1 / np.linalg.norm(z)
    first = np.linalg.norm(
        np.maximum(0, np.maximum(boxes[:, :3], -boxes[:, 3:6])), axis=1
    )
    longest = np.linalg.norm(rays, axis=2).max()
    for k in np.argsort(first):
        if first[k] > depth.max() * longest:
            break
        a = boxes[k, :3] * inv
        b = boxes[k, 3:6] * inv
        tin = np.minimum(a, b).max(2)
        tout = np.maximum(a, b).min(2)
        m = (tin >= low) & (tin <= tout) & (tin < depth)
        depth[m] = tin[m]
        ids[m] = k + 1
    lum = np.r_[0.0, boxes[:, 7]][ids]
    hits = ids[lum > 0]
    winner = 0 if not len(hits) else int(boxes[np.bincount(hits).argmax() - 1, 6])
    return lum.mean(), (lum > 0).mean(), winner


def run(out, side):
    folder = ROOT / "night"
    scene = json.loads((folder / "scene.json").read_text())
    cam = frame(scene)
    pixels = flagged()
    with out.open("w") as file:
        w = csv.writer(file)
        w.writerow(
            [
                "x",
                "y",
                "subpixels",
                "primary_emission",
                "coverage",
                "dominant_mesh",
                "half_grid_emission",
            ]
        )
        for p, b in zip(pixels, candidates(folder, scene, pixels)):
            mean, cov, m = integrate(b, cam, p, side)
            w.writerow([*p, side**2, mean, cov, m, integrate(b, cam, p, side // 2)[0]])
    print(len(pixels), "points checked", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--side", type=int, default=256)
    args = ap.parse_args()
    run(args.output, args.side)
