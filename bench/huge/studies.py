"""Second round, immutable sources from generate.py. No per-renderer baking."""

import argparse
import json
import shutil

import numpy as np
from generate import ROOT, Boxes, Scene


def derived(name, base, depth, diffuse):
    src = ROOT / base
    data = json.loads((src / "scene.json").read_text())
    assets = data.pop("assets")
    s = Scene(name, **data)
    s.items.extend(assets)
    for i, a in enumerate(assets):
        for ext in ["bin", "tga"] if a["size"] else ["bin"]:
            name = f"{i}.{ext}"
            dest = s.folder / name
            if not dest.exists():
                shutil.copyfile(src / name, dest)
    s.manifest.update(limits=[depth, diffuse], lamps=[])
    return s


def point(s, p, watts, rgb):
    s.manifest["lamps"].append({"position": p, "power": watts, "color": rgb})


def groom(studio=False):
    # Move the origin to the near plane in both backends. Verify the entire
    # character and nearest visible point on the ground lie beyond the clip.
    s = derived("studio" if studio else "groom", "hair", 1, 1)
    near = 5.3
    eye = np.array(s.manifest["eye"])
    z = s.manifest["target"] - eye
    z = z / np.linalg.norm(z)
    for i, a in enumerate(s.items):
        data = np.memmap(s.folder / f"{i}.bin", mode="r", dtype="<f4")
        xyz = data[: 3 * a["verts"]].reshape(-1, 3)
        if i == 0:
            slope = -z[2] + np.sqrt(1 - z[2] ** 2) * 9 / 32 * 36 / s.manifest["lens"]
            assert (eye[2] - np.max(xyz[:, 2])) / slope > near
        else:
            radius = 0 if a["faces"] else data[3 * a["verts"] :].max()
            assert np.min(xyz @ z) - eye @ z - radius > near
    s.manifest.pop("limits")
    s.manifest.update(near=near, orient_curves=True)
    if studio:
        # Additional production portrait. All bulbs are evaluated as distinct
        # point lights, including shadows from the rear rim through the fur.
        s.manifest.update(energy=0, sky=[0.07, 0.105, 0.19])
        for center, color, power in [
            ((-2.3, -2.05, 4.12), [1, 0.82, 0.62], 61),
            ((1.9, -2.19, 2.40), [0.62, 0.81, 1], 17),
            ((1.5, 0.94, 3.61), [0.49, 0.72, 1], 55),
        ]:
            for i in range(4):
                for j in range(3):
                    point(
                        s,
                        [
                            center[0] + (i - 1.5) * 0.26,
                            center[1],
                            center[2] + (j - 1) * 0.32,
                        ],
                        power,
                        color,
                    )
    s.save()


def bundles():
    # Identical world-space positions, widths and number of controls. A common
    # exporter writes like-oriented fibers next to one another. Blocks contain
    # counts only, with no visibility, projections, rotations or AS data.
    s = derived("bundles", "hair", 1, 1)
    s.manifest.pop("limits")
    s.manifest.update(near=5.3, orient_curves=True)
    for i, a in enumerate(s.items):
        if a["faces"]:
            continue
        name = f"{i}.bin"
        n = a["verts"] // 2
        with (ROOT / "hair" / name).open("rb") as f:
            p = np.fromfile(f, "<f4", n * 6).reshape(n, 2, 3)
            r = np.fromfile(f, "<f4", n * 2).reshape(n, 2)
        d = p[:, 1] - p[:, 0]
        axis = np.argmax(np.abs(d), axis=1)
        ray = np.arange(n)
        major = d[ray, axis]
        face = axis * 2 + (major < 0)
        side = 6

        def cell(j, d=d, ray=ray, axis=axis, major=major, side=side):
            return np.clip(
                (1 + d[ray, (axis + j) % 3] / np.maximum(1e-20, np.abs(major)))
                * (side / 2),
                0,
                side - 1,
            ).astype(np.int32)

        key = (face * side + cell(1)) * side + cell(2)
        order = np.argsort(key, kind="stable")
        counts = np.bincount(key)
        a["bundles"] = counts[counts > 0].tolist()
        assert sum(a["bundles"]) == n and np.array_equal(np.sort(order), ray)
        tmp = s.folder / (name + ".tmp")
        with tmp.open("wb") as f:
            p[order].tofile(f)
            r[order].tofile(f)
        tmp.replace(s.folder / name)
    s.save()


def studio():
    groom(studio=True)


def night():
    s = derived("night", "city", 4, 3)
    s.manifest.update(sun=[-1, -0.1, 0.68], energy=0.33, sky=[0.035, 0.074, 0.18])
    rng = np.random.default_rng(1863)
    # Geometric window panes between the structural members. Sample the
    # emissive geometry by BSDF paths in both engines, including indirect hits.
    for k in range(16):
        body = s.items[1 + 2 * k]
        body["color"] = [0.065, 0.13, 0.21]
        h = 5.0 + 2.9 * (k // 2) ** 1.45
        w = 7.5 if k % 2 else 6.8
        lights = Boxes()
        for side in (-1, 1):
            for j in range(16):
                fraction = rng.uniform(0.025, 0.42)
                z = 0.2 + j * h / 16 + 0.1
                for u in range(-3, 3):
                    x = (u + 0.5) * w / 7
                    if rng.random() < fraction:
                        lights.box(
                            x,
                            side * (w / 2 + 0.017),
                            z,
                            w / 7 - 0.15,
                            0.02,
                            h / 16 - 0.13,
                        )
                    if rng.random() < fraction:
                        lights.box(
                            side * (w / 2 + 0.017),
                            x,
                            z,
                            0.02,
                            w / 7 - 0.15,
                            h / 16 - 0.13,
                        )
        lights.add(s, [0.04] * 3, body["offsets"])
        s.items[-1]["emission"] = [
            [1.7, 0.67, 0.18],
            [0.50, 1.07, 1.9],
            [1.08, 0.78, 0.47],
            [0.12, 0.52, 1.08],
        ][k % 4]
    # Guide lights along the central avenue.
    lamps = Boxes()
    for i in range(24):
        y = -94 + i * 10
        for side in (-1, 1):
            x = 0.35 * y + 2 + side * 6
            lamps.box(x, y, 4.65, 0.27, 0.50, 0.17)
            point(s, [x, y, 4.5], 720, [1, 0.42, 0.14] if side < 0 else [0.21, 0.64, 1])
    lamps.add(s, [0.1] * 3)
    s.items[-1]["emission"] = [4, 2.5, 1]
    s.save()


def marble():
    s = derived("marble", "scan", 5, 3)
    s.items[0].update(
        kind="burley",
        color=[0.72, 0.665, 0.58],
        radius=[0.105, 0.072, 0.05],
        veins=True,
    )
    s.manifest.update(sky=[0.064, 0.098, 0.17], sun=[0.88, 0.3, 0.82], energy=4.6)
    point(s, [-0.9, -0.58, 1.72], 36, [0.48, 0.67, 1])
    point(s, [-1, 1.1, 1.22], 8, [1, 0.72, 0.44])
    s.save()


def gallery():
    s = derived("gallery", "texture", 8, 3)
    s.manifest.update(energy=0, sky=[0, 0, 0])
    s.items[12]["color"] = [0.16, 0.12, 0.1]
    room, brass, glass, strips = Boxes(), Boxes(), Boxes(), Boxes()
    room.box(0, -7, -0.52, 16, 18, 0.30)
    room.box(0, -7, 7.40, 16, 18, 0.3)
    room.box(0, -15.93, -0.24, 16, 0.12, 7.68)
    for side in (-1, 1):
        room.box(side * 7.96, -7, -0.24, 0.12, 18, 7.68)
    for i in range(5):
        brass.box(2.9 * (i - 2), -1.54, -0.16, 0.089, 0.18, 7.53)
    for row in range(4):
        z = row * 2.45
        brass.box(0, -1.56, z - 0.135, 12.28, 0.22, 0.12)
        if row == 3:
            break
        for col in range(4):
            x = 2.9 * (col - 1.5)
            glass.box(x, -1.48, z + 0.01, 2.80, 0.039, 2.28)
            brass.box(x, 0, z + 0.0005, 2.25, 2.28, 0.025)
            strips.box(x, -1.07, z + 2.239, 1.96, 0.075, 0.048)
            for side in (-1, 1):
                point(
                    s,
                    [x + side * 0.94, -1.19, z + 1.84],
                    28,
                    [1, 0.72, 0.51] if side == 1 else [0.63, 0.80, 1],
                )
            point(s, [x, 0.93, z + 1.51], 18, [1, 0.64, 0.34])
    for i in range(6):
        point(s, [-5 + 2 * i, -5.3, 6.83], 120, [1, 0.85, 0.70])
    room.add(s, [0.23, 0.27, 0.29])
    brass.add(s, [0.87, 0.61, 0.29])
    s.items[-1]["kind"] = "mirror"
    glass.add(s, [0.985, 0.994, 1])
    s.items[-1].update(kind="glass", ior=1.5)
    strips.add(s, [0.15] * 3)
    s.items[-1]["emission"] = [2.7, 1.6, 0.81]
    s.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "scene", choices=["groom", "bundles", "studio", "night", "gallery", "marble"]
    )
    globals()[parser.parse_args().scene]()
