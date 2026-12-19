"""Ray through the center of a 12x12 tile. Distances are in scene units.
Measure probabilities, not intensity, and verify the new Jacobian by quadrature.
"""

from pathlib import Path
import numpy as np
import sys, json
from references import root
from evidence import table


def unit(a):
    return a / np.linalg.norm(a)


def check(frame):
    with (root / "hero" / frame / "scene.json").open() as f:
        data = json.load(f)
    cam = data["cameras"][0]
    o = np.array(cam["position"])
    fwd = unit(cam["target"] - o)
    right = unit(np.cross(fwd, cam["up"]))
    up = np.cross(right, fwd)
    ray = unit(
        fwd + ((246 - 960) * right + (540 - 138) * up) * (cam["sensor_width_mm"] / 1920 / cam["lens_mm"])
    )
    fog = data["environment"]["fog_box"]
    aabb = np.array(fog["center"]) + np.array([[-0.5], [0.5]]) * fog["size"]
    wall = (aabb - o) / ray
    seg = np.array([max(wall.min(0).max(), 0), wall.max(0).min()])
    rows = []
    for lamp in data["lights"]:
        l = lamp["kind"]
        if l["type"] != "area":
            continue
        p = np.array(l["position"])
        normal = unit(l["target"] - p)
        x = unit(np.cross(normal, [0, 0, 1]))
        y = np.cross(-normal, x)
        q = p - o
        nd = normal @ ray
        plane = (normal @ q) / nd
        local = ray * plane - q
        gap = abs(np.array([x @ local, y @ local])) - 0.5 * np.array(l["size"])
        edge = np.linalg.norm(np.maximum(0, gap))
        near, far = sorted(np.sign(nd) * (seg - plane))
        near = max(near, 0.0)
        width = min(l["size"])
        if not (abs(nd) > 0.125 and far > near and edge < width and near < max(l["size"])):
            continue
        h = width / 2 + edge
        norm = np.log((far + h) / (near + h))
        delta = q @ ray
        perp = delta * ray - q
        r = np.sqrt(perp @ perp + np.dot(l["size"], l["size"]) / 12)
        center = np.arctan2(nd, normal @ perp * r**-1)

        def C(z):
            return np.sin(
                np.clip(np.arctan2(plane + np.sign(nd) * z - delta, r) - center, -np.pi / 2, np.pi / 2)
            )

        u = (np.arange(65536) + 0.5) / 65536
        z = (near + h) * np.exp(u * norm) - h
        assert np.all((z >= near) & (z <= far))
        for degree in (0, 1, 2):
            actual = (z**degree * (z + h) * norm).mean()
            exact = (far ** (degree + 1) - near ** (degree + 1)) / (degree + 1)
            np.testing.assert_allclose(actual, exact, rtol=1e-7)
        for dz in [0.02, 0.05, 0.1, 0.25, 0.5]:
            z = min(far, near + dz)
            rows.append(
                dict(
                    frame=frame,
                    lamp=lamp["id"],
                    clearance_u=-gap[0],
                    clearance_v=-gap[1],
                    near=near,
                    far=far,
                    interval=dz,
                    uniform=(z - near) / (seg[1] - seg[0]),
                    projected=(C(z) - C(near)) / (C(far) - C(near)),
                    panel=np.log((z + h) / (near + h)) / norm,
                )
            )
    return rows


if __name__ == "__main__":
    rows = check("stage")
    table(Path(sys.argv[1]) / "panel-distribution.csv", rows)
    print(rows[2])
