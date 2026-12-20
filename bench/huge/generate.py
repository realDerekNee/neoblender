"""Build identical binary assets for both engines. No GPU, Blender or network needed."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path("target/huge")
WHITE = [0.67, 0.57, 0.43]
rng = np.random.default_rng(7319)


class Scene:
    def __init__(self, name, eye, target, lens, sun, sky, energy=5.0):
        self.folder = ROOT / name
        self.folder.mkdir(parents=True, exist_ok=True)
        self.items = []
        self.manifest = {
            "eye": eye,
            "target": target,
            "lens": lens,
            "sun": sun,
            "energy": energy,
            "sky": sky,
            "assets": self.items,
        }

    def save(self):
        (self.folder / "scene.json").write_text(json.dumps(self.manifest))
        print(
            self.folder,
            "BLAS",
            len(self.items),
            "instances",
            sum(len(a["offsets"]) for a in self.items),
            "expanded triangles",
            sum(len(a["offsets"]) * a["faces"] for a in self.items),
            "strands",
            sum(a["verts"] // 2 for a in self.items if not a["faces"]),
        )

    def asset(self, vertices, faces, color, offsets=((0, 0, 0),), radii=None, uv=None, size=0):
        key = str(len(self.items))
        n = len(vertices)
        assert (faces is None) == (radii is not None)
        with (self.folder / (key + ".bin")).open("wb") as f:
            np.asarray(vertices, "<f4").reshape(n, 3).tofile(f)
            if radii is not None:
                np.asarray(radii, "<f4").reshape(n).tofile(f)
            else:
                np.asarray(faces, "<u4").reshape(len(faces), 3).tofile(f)
            if uv is not None:
                np.asarray(uv, "<f4").reshape(n, 2).tofile(f)
        self.items.append(
            {
                "verts": n,
                "faces": 0 if faces is None else len(faces),
                "color": color,
                "size": size,
                "offsets": offsets,
            }
        )
        return self.folder / (key + ".tga")


class Boxes:
    def __init__(self):
        self.p, self.f = [], []

    def box(self, x, y, z, w, depth, h):
        base = len(self.p)
        for t in [z, z + h]:
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                self.p.append([x + i * w / 2, y + j * depth / 2, t])
        for a, b, c, d in [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            *[(i, (i + 1) % 4, (i + 1) % 4 + 4, i + 4) for i in range(4)],
        ]:
            self.f.extend([[base + a, base + b, base + c], [base + a, base + c, base + d]])

    def add(self, scene, color, *args):
        scene.asset(self.p, self.f, color, *args)


def floor(scene, z, color):
    b = Boxes()
    b.box(0, 0, z - 1, 4000, 4000, 1)
    b.add(scene, color)


def city():
    s = Scene("city", [-85, -128, 80], [20, 42, 21], 42, [-1, -0.32, 0.59], [0.28, 0.43, 0.72], 6.2)
    floor(s, -0.04, [0.082, 0.11, 0.145])
    offsets = [[] for _ in range(16)]
    for i in range(-90, 90):
        for j in range(-90, 90):
            x, y = 12 * i + 3 * (i // 4), 12 * j + 3 * (j // 5)
            # Break the grid with a diagonal waterfront and cluster towers around two hubs.
            if abs(x - 0.35 * y - 2) < 13 + 6 * np.cos(y * 0.023):
                continue
            distance = min(np.hypot(x - 30, y - 46), np.hypot(x + 66, y - 85))
            h = min(7, int(rng.uniform(0, 4) + 5 * np.exp(-distance / 55)))
            offsets[2 * h + int(rng.integers(2))].append([x, y, 0])
    for k, positions in enumerate(offsets):
        if not positions:
            continue
        h = 5.0 + 2.9 * (k // 2) ** 1.45
        body, trim = Boxes(), Boxes()
        trim.box(0, 0, 0, 10.3, 10.3, 0.2)
        w = 7.5 if k % 2 else 6.8
        body.box(0, 0, 0.2, w, w, h)
        # Recessed bays, mullions, sun shades and mechanical penthouses.
        for side in [-1, 1]:
            for j in range(16):
                z = 0.2 + j * h / 16
                trim.box(0, side * w / 2, z, w + 0.38, 0.42, 0.075)
                trim.box(side * w / 2, 0, z, 0.42, w + 0.38, 0.075)
                for u in range(7):
                    x = (u - 3) * w / 7
                    trim.box(x, side * w / 2, z + 0.025, 0.115, 0.34, h / 16 - 0.025)
                    trim.box(side * w / 2, x, z + 0.025, 0.34, 0.115, h / 16 - 0.025)
        trim.box(0, 0, h + 0.2, w + 0.3, w + 0.3, 0.22)
        body.box(-1, 0, h + 0.42, w * 0.52, w * 0.7, 1.5)
        for j in range(5):
            trim.box(2.1, j - 2, h + 0.42, 1.35, 0.77, 0.48)
        if k >= 10:
            trim.box(-1, 0, h + 1.92, 0.14, 0.14, 5)
        body.add(s, [0.065, 0.16, 0.23] if k % 2 else [0.15, 0.16, 0.175], positions)
        trim.add(s, [[0.7, 0.53, 0.32], [0.47, 0.56, 0.58], [0.48, 0.27, 0.15]][k % 3], positions)
    s.save()


def scan():
    # Stanford Computer Graphics Laboratory, Lucy, VRIP 0.5 mm. Keep all indices as shipped.
    s = Scene("scan", [0.83, 3.35, 1.03], [0, 0, 0.94], 47, [0.93, 0.7, 1.2], [0.155, 0.225, 0.36], 5.9)
    with (ROOT / "lucy.ply").open("rb") as f:
        header = f.read(1024).split(b"end_header\n")[0]
        assert b"binary_big_endian" in header and b"vertex 14027872" in header
        f.seek(len(header) + 11)
        p = np.fromfile(f, ">f4", 14027872 * 3).reshape(-1, 3).astype("f4")
        p -= [690, -120, 193]
        p *= 0.002
        tri = np.fromfile(f, [("count", "u1"), ("idx", ">u4", 3)])
        assert len(tri) == 28055742 and np.all(tri["count"] == 3)
        s.asset(p, tri["idx"], WHITE)
    s.save()


def ellipsoid(scene, center, axes, color, hairs=0):
    center, axes = np.array(center), np.array(axes)
    u, v = np.meshgrid(np.arange(96) * np.pi / 48, np.linspace(-1.57, 1.57, 61))
    p = np.stack([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)], axis=-1)
    i = np.arange(96 * 60)
    j = i + 1 - (i % 96 == 95) * 96
    f = np.column_stack([i, j, j + 96, i, j + 96, i + 96]).reshape(-1, 3)
    scene.asset((center + axes * p).reshape(-1, 3), f, color)
    if hairs:
        # Uniform sphere by area, grouped locally for spatially coherent BLAS input.
        for offset in range(0, hairs, 2000000):
            n = min(2000000, hairs - offset)
            assert n % 1000 == 0
            a = np.repeat(np.arange(n // 1000, dtype="f4"), 1000)
            b = np.tile(np.arange(1000, dtype="f4"), n // 1000)
            u = (b + rng.random(n, dtype="f4")) * (2 * np.pi / 1000)
            z = 2 * (offset + (a + rng.random(n, dtype="f4")) * 1000) / hairs - 1
            r = np.sqrt(1 - z * z)
            d = np.column_stack([r * np.cos(u), r * np.sin(u), z])
            pts = np.empty((n, 2, 3), "f4")
            pts[:, 0] = center + d * axes
            d[:, 2] -= 0.44
            d[:, 0] += 0.18 * np.sin(32 * z + np.sin(7 * u))
            d += 0.31 * (rng.random((n, 3), dtype="f4") - 0.5)
            pts[:, 1] = pts[:, 0] + d * rng.uniform(0.018, 0.058, (n, 1))
            widths = np.empty((n, 2), "f4")
            widths[:] = [0.00105, 0.00014]
            scene.asset(pts.reshape(-1, 3), None, color, radii=widths)


def hair():
    s = Scene("hair", [1.16, -6.15, 2.04], [0, 0, 1.40], 38, [-1, -0.64, 1.19], [0.49, 0.57, 0.78], 5.4)
    floor(s, -0.03, [0.065, 0.155, 0.19])
    gold = [0.8, 0.29, 0.063]
    ellipsoid(s, [0, 0, 0.74], [0.76, 0.65, 0.77], gold, 3000000)
    ellipsoid(s, [0, -0.03, 1.46], [0.99, 0.77, 0.8], gold, 5000000)
    for side in [-1, 1]:
        ellipsoid(s, [side * 0.46, 0.035, 2.23], [0.235, 0.22, 0.62], gold, 500000)
        ellipsoid(s, [side * 0.46, -0.15, 2.39], [0.145, 0.078, 0.34], [0.8, 0.18, 0.09])
        ellipsoid(s, [side * 0.48, -0.39, 0.21], [0.34, 0.39, 0.23], WHITE, 500000)
        ellipsoid(s, [side * 0.35, -0.77, 1.54], [0.085, 0.078, 0.107], [0.009, 0.011, 0.019])
        ellipsoid(s, [side * 0.35 - 0.03, -0.84, 1.58], [0.022] * 3, [0.98] * 3)
        ellipsoid(s, [side * 0.15, -0.787, 1.28], [0.195, 0.11, 0.14], WHITE)
    ellipsoid(s, [0, -0.916, 1.37], [0.087, 0.04, 0.059], [0.11, 0.025, 0.018])
    s.save()


def glaze(path, n, k):
    """Bottom-up uncompressed BGRA8, linear. Every tile has a unique pattern and micrograin."""
    u = (np.arange(n, dtype="f4") + 0.5) / n
    base = [[26, 47, 112], [103, 18, 6], [8, 72, 68], [31, 17, 52]][k % 4]
    with path.open("wb") as f:
        f.write(struct.pack("<BBB9xHHBB", 0, 0, 2, n, n, 32, 8))
        for row in range(0, n, 256):
            v = u[row : row + 256, None]
            waves = (16 + 2 * k) * np.pi * u + v * 4 * np.pi
            phi = (v * 6 + 0.14 * np.cos(waves) + 0.08 * np.sin(waves * 2)) * np.pi
            mask = (np.cos(phi) > 0.75) | (np.sin(2 * phi + np.sin(waves)) > 0.945)
            gold = (np.cos(16 * np.pi * v) > 0.96) | (np.sin(waves * 3 + 3 * phi) > 0.94)
            img = np.empty((*mask.shape, 4), np.uint8)
            grain = 5 * rng.standard_normal(mask.shape, dtype="f4")
            for j in range(3):
                c = np.where(gold, [202, 112, 27][j], np.where(mask, 201, base[j]))
                img[:, :, 2 - j] = np.clip(c + grain, 0, 255)
            img[:, :, 3] = 255
            img.tofile(f)


def texture():
    s = Scene("texture", [1.5, -14.5, 4.2], [0, 0, 3.4], 37, [-1, -1, 1.3], [0.32, 0.42, 0.61], 5.5)
    plinth = Boxes()
    plinth.box(0, 1.6, -4.0, 40, 0.2, 16)
    for k in range(12):
        row, col = divmod(k, 4)
        if not col:
            plinth.box(0, 0, 2.45 * row - 0.15, 13, 3.05, 0.15)
        n = 8192
        u, v = np.meshgrid(np.linspace(0, 1, 193), np.linspace(0, 1, 97))
        t = u * np.pi * 2
        r = (
            0.36
            + 0.57 * np.sin((v ** (0.8 + 0.14 * (k % 4))) * np.pi) ** 2
            + 0.09 * np.cos(6 * v * np.pi + 0.4 * k)
            + 0.012 * np.cos(16 * t)
        )
        p = np.stack([r * np.cos(t), r * np.sin(t), v * 2.12], axis=-1)
        i = np.arange(96 * 193)
        i = i[i % 193 < 192]
        f = np.column_stack([i, i + 1, i + 194, i, i + 194, i + 193]).reshape(-1, 3)
        texture = s.asset(
            p.reshape(-1, 3),
            f,
            [1] * 3,
            [[2.9 * (col - 1.5), 0, 2.45 * row]],
            uv=np.column_stack([u.ravel(), v.ravel()]),
            size=n,
        )
        glaze(texture, n, k)
    plinth.add(s, [0.19, 0.14, 0.105])
    s.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=["city", "hair", "scan", "texture"])
    args = parser.parse_args()
    globals()[args.scene]()
