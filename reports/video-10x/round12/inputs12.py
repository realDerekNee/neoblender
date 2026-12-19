"""Build three new 10-second shots from geometry only, before seeing any frames."""

from common12 import p, r, b
import inputs11 as source
from inputs11 import Model, mesh, panel, sun, library, Rotation
import numpy as np

source.r = r
assets = dict(
    cloister=library / "dl/lone-monk/lone-monk_cycles_and_exposure-node_demo.blend",
    attic=library / "dl/attic/x/attic.blend",
    cone=library / "dl/sprite-fright/x/030_0020_A/lib/props/pine_cone/pine_cone.blend",
)


def cloister(m):
    palette = [
        ("marble smooth", [0.80, 0.67, 0.47]),
        ("column marble", [0.83, 0.74, 0.56]),
        ("marble", [0.68, 0.49, 0.31]),
        ("pavement", [0.39, 0.31, 0.22]),
        ("clay", [0.47, 0.18, 0.086]),
        ("grass", [0.148, 0.254, 0.066]),
        ("iron", [0.052, 0.049, 0.039]),
        ("copper", [0.20, 0.25, 0.152]),
        ("white", [0.86, 0.81, 0.71]),
        ("roof", [0.40, 0.108, 0.053]),
        ("terracotta", [0.65, 0.222, 0.092]),
        ("wood", [0.151, 0.069, 0.032]),
        ("brick", [0.45, 0.201, 0.098]),
        ("glass", [0.061, 0.117, 0.154]),
        ("dark", [0.046, 0.038, 0.036]),
    ]
    # Batch the brickwork by material. Both renderers see precisely the same BLAS inputs.
    groups = {}
    for _, mat, v, n, tri in mesh("cloister"):
        g = groups.setdefault(mat, [[], [], [], 0])
        g[0].append(v)
        g[1].append(n)
        g[2].append(tri + g[3])
        g[3] += len(v)
    for i, (mat, (v, n, tri, _)) in enumerate(groups.items()):
        col = next((c for key, c in palette if key in mat), [0.72, 0.56, 0.37])
        m.add(f"courtyard-{i}", np.vstack(v), np.vstack(n), np.concatenate(tri), col, 0, 0.77)
    return (
        [[16.6, 14.4, 1.35], [21.9, 15.7, 1.92], [20, 20, 1.61], [20.06, 20, 1.47]],
        24,
        dict(world=dict(color=[0.52, 0.735, 1], strength=0.68), lights=[sun([0.45, -0.25, -0.86], 4.6)]),
    )


def attic(m):
    # Rematerialize by physical part. Keep normals and topology intact.
    ((_, _, v, n, tri),) = list(mesh("attic"))
    spin = Rotation.from_euler("z", -42, degrees=True)
    pts = spin.apply(v + [3.94, 0.45, -v[:, 2].min()]) * 0.495 + [0, -0.29, 0.0002]
    normals = spin.apply(n)
    faces = tri.reshape(-1, 3)
    z = v[faces, 2].mean(1)
    colors = [
        ([0.03, 0.064, 0.091], 0.80, 0.225),
        ([0.87, 0.475, 0.134], 0.94, 0.167),
        ([0.76, 0.389, 0.103], 0.88, 0.248),
        ([0.065, 0.022, 0.013], 0.17, 0.32),
        ([0.50, 0.627, 0.692], 0.98, 0.152),
    ]
    groups = np.select(
        [z < 0.04, z < 0.90, z < 1.195, z < 1.72, z < 2.03, z < 2.30, z < 2.56],
        [1, 3, 1, 0, 2, 1, 0],
        default=4,
    )
    for j, (col, metal, rough) in enumerate(colors):
        ids, index = np.unique(faces[groups == j].ravel(), return_inverse=True)
        if len(ids):
            m.add(f"refractor-{j}", pts[ids], normals[ids], index.ravel(), col, metal, rough)
    m.cove([0.062, 0.096, 0.152])
    return (
        [[-1.33, -3.38, 1.32], [1.35, -3.14, 1.0], [0, -0.26, 0.693], [0.015, -0.235, 0.68]],
        39,
        dict(
            world=dict(color=[0.81, 0.871, 1], strength=0.225),
            lights=[
                panel("left", [-1.29, -1.75, 2.17], [0.38, 1.71], 65, [1, 0.835, 0.604]),
                panel("edge", [1.27, 0.49, 1.75], [0.19, 1.3], 39, [0.645, 0.817, 1]),
                panel("strip", [-0.1, 0.8, 1.97], [1.12, 0.27], 29, [1, 0.924, 0.815]),
            ],
        ),
    )


def cone(m):
    prop = list(mesh("cone"))
    recipe = [
        (-0.67, -0.54, 3.35, 0, 0),
        (-0.61, 0.14, 2.7, 25, -45),
        (0.60, 0.13, 2.95, -35, 61),
        (-0.085, 0.17, 3.28, 12, 135),
    ]
    for j, (x, y, scale, lean, yaw) in enumerate(recipe):
        spin = Rotation.from_euler("xz", [lean, yaw], degrees=True)
        z = min(spin.apply(v)[:, 2].min() for _, _, v, _, _ in prop)
        for i, (obj, _, v, n, tri) in enumerate(prop):
            col = [[0.54, 0.181, 0.036], [0.205, 0.075, 0.024], [0.41, 0.222, 0.073], [0.31, 0.122, 0.041]][
                j
            ]
            if "stalk" in obj:
                col = [c * 0.43 for c in col]
            m.add(
                f"TrackedMeshFir{i}" if j == 0 else f"still-{j}-{i}",
                scale * (spin.apply(v) - [0, 0, z]) + [x, y, 0.0001],
                spin.apply(n),
                tri,
                col,
                0,
                0.59,
            )
    m.cove([0.592, 0.603, 0.476])
    return (
        [[-0.32, -2.68, 1.16], [0.36, -2.58, 0.86], [-0.173, -0.28, 0.27], [0.175, -0.26, 0.255]],
        41,
        dict(
            world=dict(color=[0.604, 0.76, 1], strength=0.27),
            lights=[
                panel("sun", [-1.42, -1.67, 1.54], [0.24, 0.26], 85, [1, 0.855, 0.65]),
                panel("sky", [0.85, 0.47, 2.03], [1.04, 1.83], 22, [0.659, 0.855, 1]),
            ],
            translation=[1.34, 0, 0],
        ),
    )


if __name__ == "__main__":
    out = {}
    for fn in (cloister, attic, cone):
        k = fn.__name__
        model = Model()
        track, lens, facts = fn(model)
        facts["camera"] = dict(lens_mm=lens, position=track[0], forward=[0, 1, 0])
        d = r / k
        d.mkdir(exist_ok=True)
        model.save(d)
        for f, data in [("scene", facts), ("track", track)]:
            b.save(d / (f + ".json"), data)
        out[k] = dict(
            source=str(assets[k].relative_to(library)),
            sha=b.digest(assets[k]),
            parts=len(model.doc["meshes"]),
            materials=len(model.doc["materials"]),
            track=track,
            facts=facts,
            inputs={f.name: b.digest(f) for f in sorted(d.iterdir())},
        )
        print(k, out[k]["parts"], out[k]["materials"])
    if (p / "inputs.json").exists():
        assert b.read(p / "inputs.json") == out
    else:
        b.save(p / "inputs.json", out)
