"""Rebuild frozen inputs using local CC0/CC BY meshes. Do not load the rendered previews."""

from common11 import root, p, r, b
from scenes import material, panel, sun, load, studio
import struct
import json
import numpy as np
from scipy.spatial.transform import Rotation

library = root.parents[1] / ".scene-library"
assets = dict(
    quay=library / "dl/bistro/x/bistro.blend",
    pendant=library / "work/lynxsdesign/web/scene.raw.glb",
    tea=library / "dl/cube-diorama/x/cube_diorama/cube_diorama.blend",
)


class Model:
    def __init__(self):
        self.doc = dict(
            asset=dict(version="2.0"),
            scene=0,
            scenes=[dict(nodes=[])],
            nodes=[],
            meshes=[],
            materials=[],
            accessors=[],
            bufferViews=[],
            buffers=[{}],
        )
        self.buf = bytearray()
        self.colors = {}

    def attr(self, v, scalar=False):
        if not scalar:
            v = v[:, [0, 2, 1]] * [1, 1, -1]
        v = np.ascontiguousarray(v, dtype="<u4" if scalar else "<f4")
        m = self.doc
        m["bufferViews"].append(dict(buffer=0, byteOffset=len(self.buf), byteLength=v.nbytes))
        self.buf.extend(v.tobytes())
        m["accessors"].append(
            dict(
                bufferView=len(m["bufferViews"]) - 1,
                componentType=5125 if scalar else 5126,
                count=len(v),
                type="SCALAR" if scalar else "VEC3",
                min=np.atleast_1d(v.min(0)).tolist(),
                max=np.atleast_1d(v.max(0)).tolist(),
            )
        )
        return len(m["accessors"]) - 1

    def add(self, name, pos, normal, tri, col, metal=0, rough=0.74):
        m = self.doc
        key = tuple(col) + (metal, rough)
        if key not in self.colors:
            self.colors[key] = len(m["materials"])
            m["materials"].append(material(name, col, metal, rough))
        prim = dict(
            attributes=dict(POSITION=self.attr(pos), NORMAL=self.attr(normal)),
            indices=self.attr(tri, True),
            material=self.colors[key],
        )
        m["scenes"][0]["nodes"].append(len(m["nodes"]))
        m["nodes"].append(dict(mesh=len(m["meshes"]), name=name))
        m["meshes"].append(dict(name=name, primitives=[prim]))

    def cove(self, color):
        m = self.doc
        name = m["nodes"][0]["name"]
        m["nodes"][0]["name"] = "Washing-Machine"
        self.buf = studio(m, bytes(self.buf))
        m["nodes"][0]["name"] = name
        m["scenes"][0]["nodes"] = list(range(len(m["nodes"])))
        m["materials"][-1] = material("seamless", color, 0, 0.68)

    def save(self, d):
        self.doc["buffers"][0]["byteLength"] = len(self.buf)
        header = json.dumps(self.doc, separators=(",", ":")).encode()
        header += b" " * (-len(header) % 4)
        (d / "scene.raw.glb").write_bytes(
            struct.pack("<4sIIII", b"glTF", 2, 28 + len(header) + len(self.buf), len(header), 0x4E4F534A)
            + header
            + struct.pack("<I4s", len(self.buf), b"BIN\0")
            + self.buf
        )


def mesh(k):
    with np.load(r / (k + ".npz")) as f:
        for part in f.files:
            if not part.endswith("|p"):
                continue
            obj, _, mat, _ = part.split("|")
            yield obj, mat.lower(), f[part], f[part[:-1] + "n"], f[part[:-1] + "t"]


def quay(m):
    colors = [
        ("foliage", [0.114, 0.255, 0.075]),
        ("leaf", [0.071, 0.16, 0.042]),
        ("wood_painted", [0.09, 0.235, 0.22]),
        ("wood", [0.255, 0.132, 0.072]),
        ("brick", [0.58, 0.235, 0.124]),
        ("metal", [0.054, 0.081, 0.101]),
        ("glass", [0.055, 0.129, 0.182]),
        ("curtain", [0.83, 0.68, 0.44]),
        ("chair", [0.59, 0.135, 0.055]),
        ("roof", [0.18, 0.207, 0.25]),
        ("road", [0.28, 0.254, 0.244]),
        ("street", [0.36, 0.34, 0.31]),
        ("asphalt", [0.2, 0.195, 0.182]),
        ("awning", [0.66, 0.14, 0.067]),
        ("paris", [0.68, 0.54, 0.38]),
    ]
    for idx, (_, mat, v, n, tri) in enumerate(mesh("quay")):
        col = next((rgb for word, rgb in colors if word in mat), [0.56, 0.45, 0.35])
        m.add(f"block-{idx}", v, n, tri, col)
    return (
        [[-9.84, -1.49, 3.42], [-6.02, -0.85, 2.31], [4, 0.82, 1.68], [7, 1.72, 2.63]],
        26,
        dict(world=dict(color=[0.55, 0.72, 1], strength=0.75), lights=[sun([0.42, -0.38, -0.84], 3.9)]),
    )


def pendant(m):
    scene, buf = load(assets["pendant"])

    def attr(i):
        a = scene["accessors"][i]
        view = scene["bufferViews"][a["bufferView"]]
        dt = {5126: "<f4", 5125: "<u4", 5123: "<u2"}[a["componentType"]]
        width = 3 if a["type"] == "VEC3" else 1
        assert "byteStride" not in view or view["byteStride"] == width * np.dtype(dt).itemsize
        v = np.frombuffer(buf, dt, a["count"] * width, view.get("byteOffset", 0) + a.get("byteOffset", 0))
        return v.reshape(-1, 3) if width > 1 else v

    for idx, color, metal, rough in [
        (77, [0.925, 0.51, 0.19], 0.96, 0.18),
        (78, [0.09, 0.149, 0.193], 0.89, 0.24),
    ]:
        node = scene["nodes"][idx]
        rot = Rotation.from_quat(node["rotation"])
        (pr,) = scene["meshes"][node["mesh"]]["primitives"]
        v = rot.apply(attr(pr["attributes"]["POSITION"]) * node["scale"]) + node["translation"]
        n = rot.apply(attr(pr["attributes"]["NORMAL"]))
        v = (v - [-2.54456, 1.92437, -1.93617]) * 10.5
        m.add(
            node["name"],
            v[:, [0, 2, 1]] * [1, -1, 1] + [0, -0.27, 0.415],
            n[:, [0, 2, 1]] * [1, -1, 1],
            attr(pr["indices"]),
            color,
            metal,
            rough,
        )
    m.cove([0.045, 0.091, 0.12])
    return (
        [[-1.34, -2.95, 1.1], [1.29, -2.68, 0.65], [0, -0.26, 0.638], [0, -0.26, 0.638]],
        39,
        dict(
            world=dict(color=[0.56, 0.65, 0.85], strength=0.43),
            lights=[
                panel("box", [-1.27, -1.56, 1.8], [0.64, 1.42], 46, [1, 0.82, 0.65]),
                panel("strip", [1.17, -0.62, 1.12], [0.13, 1.53], 25, [0.64, 0.79, 1]),
                panel("crown", [0.08, 0.8, 1.74], [0.65, 0.46], 21, [1, 0.92, 0.74]),
            ],
        ),
    )


def tea(m):
    for i, (obj, mat, v, n, t) in enumerate(mesh("tea")):
        name = f"prop{i}"
        rough = 0.51
        if obj == "Desk":
            shift = [0, 0, -0.4801]
            col = [0.49, 0.256, 0.113] if mat == "wood 2" else [0.18, 0.067, 0.027]
            rough = 0.34
        elif obj == "Tea Cup":
            name = "TrackedMeshCup"
            col = [0.81, 0.133, 0.044]
            shift = [-0.191, -0.107, 0.0001]
            rough = 0.245
        elif obj == "Tea Pot":
            shift = [-0.032, 0.087, 0.0006]
            col = [0.054, 0.324, 0.325]
            rough = 0.25
        elif obj.startswith("Book"):
            j = int(obj[-1]) if obj[-1].isdigit() else 0
            shift = [0.216 + j * 0.009, 0.07, 0.03 * j]
            col = (
                [0.85, 0.74, 0.5]
                if "pages" in mat
                else [[0.54, 0.128, 0.048], [0.125, 0.159, 0.30], [0.842, 0.42, 0.095]][j]
            )
        else:
            shift = [-0.269, 0.071, 0.0001]
            col = (
                [0.36, 0.21, 0.55]
                if "bluebell" in mat
                else [0.45, 0.17, 0.085]
                if "pot" in mat
                else [0.09, 0.225, 0.064]
            )
        m.add(name, (v + shift) * 3 + [0, -0.25, 0.15], n, t, col, 0, rough)
    m.cove([0.145, 0.172, 0.169])
    return (
        [[-0.43, -2.58, 1.17], [0.32, -2.36, 0.89], [-0.091, -0.34, 0.287], [0.097, -0.36, 0.281]],
        43,
        dict(
            world=dict(color=[0.69, 0.77, 0.91], strength=0.33),
            lights=[
                panel("silk", [-1.32, -1.58, 2.2], [0.81, 0.66], 60, [1, 0.86, 0.69]),
                panel("window", [1.34, 0.29, 1.96], [0.61, 1.53], 32, [0.69, 0.835, 1]),
            ],
            translation=[1.146, 0, 0],
        ),
    )


if __name__ == "__main__":
    out = {}
    for fn in (quay, pendant, tea):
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
