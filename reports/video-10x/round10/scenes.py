"""One deterministic composition per CC BY source. Reads geometry and textures, no renderer."""

from pathlib import Path
import sys
import struct
import math
import json
import copy
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r10"
sys.path.insert(0, str(p.parent / "round9"))
from inputs import material, prepare, panel, sun, studio  # noqa: E402

sources = {"grove": "dogwalk3", "flacon": "italian-flat2", "carom": "billiard-room3"}


def load(file):
    raw = file.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    return json.loads(raw[20 : 20 + n]), raw[28 + n :]


def product(src, data):
    # Recover only three meshes, their coordinates, indices and normals. No apartment dependencies.
    m = dict(
        asset={"version": "2.0"},
        scene=0,
        scenes=[dict(nodes=[0, 1, 2])],
        nodes=[],
        meshes=[],
        accessors=[],
        bufferViews=[],
        buffers=[{}],
        materials=[],
    )
    buf = bytearray()

    def take(idx):
        a = src["accessors"][idx].copy()
        view = src["bufferViews"][a["bufferView"]].copy()
        pos = view.get("byteOffset", 0)
        view["byteOffset"] = len(buf)
        buf.extend(data[pos : pos + view["byteLength"]])
        buf.extend(bytes(-len(buf) % 4))
        a["bufferView"] = len(m["bufferViews"])
        m["bufferViews"].append(view)
        m["accessors"].append(a)
        return len(m["accessors"]) - 1

    for i, col, metal, rough in [
        (7, [0.063, 0.36, 0.33], 0.91, 0.195),
        (151, [0.95, 0.61, 0.24], 1.0, 0.14),
        (159, [0.85, 0.51, 0.26], 0.91, 0.245),
    ]:
        n = src["nodes"][i]
        (q,) = src["meshes"][n["mesh"]]["primitives"]
        primitive = dict(
            attributes={k: take(v) for k, v in q["attributes"].items() if k in ("POSITION", "NORMAL")},
            indices=take(q["indices"]),
            material=len(m["materials"]),
        )
        m["materials"].append(material(n["name"], col, metal, rough))
        t = [
            (x - y) * 3.2 + z
            for x, y, z in zip(n["translation"], [1.5202, 0.5, -7.46485], [0, 0, 0.36], strict=True)
        ]
        if i == 159:
            t = [0, 0, 0.36]
        m["nodes"].append(
            dict(
                name=n["name"],
                mesh=len(m["meshes"]),
                translation=t,
                rotation=n["rotation"],
                scale=[s * 3.2 for s in n["scale"]],
            )
        )
        m["meshes"].append(dict(name=n["name"], primitives=[primitive]))
    # Use the same geometry generator for an infinity cove as in R9.
    name = m["nodes"][0]["name"]
    m["nodes"][0]["name"] = "Washing-Machine"
    body = studio(m, bytes(buf))
    m["nodes"][0]["name"] = name
    m["scenes"][0]["nodes"] = [0, 1, 2, 3]
    m["materials"][-1] = material("Plum cove", [0.111, 0.061, 0.088], 0, 0.62)
    return m, body


def ball(m, body, name, pos, col):
    # Original smooth 64 x 32 sphere on the surveyed tabletop. All coordinates are Z up here.
    def attr(values, kind, dtype):
        a = np.array(values, dtype=dtype)
        idx = len(m["bufferViews"])
        m["bufferViews"].append(dict(buffer=0, byteOffset=len(body), byteLength=a.nbytes))
        body.extend(a.tobytes())
        m["accessors"].append(
            dict(
                bufferView=idx,
                componentType=5126 if kind == "VEC3" else 5125,
                count=len(a),
                type=kind,
                min=np.atleast_1d(a.min(0)).tolist(),
                max=np.atleast_1d(a.max(0)).tolist(),
            )
        )
        return len(m["accessors"]) - 1

    normals = []
    tri = []
    for j in range(33):
        phi = (j - 16) * math.pi / 32
        for i in range(64):
            theta = i * math.pi / 32
            normals.append(
                [math.cos(phi) * math.cos(theta), math.sin(phi), -math.cos(phi) * math.sin(theta)]
            )
            if j == 32:
                continue
            a, b = j * 64 + i, j * 64 + (i + 1) % 64
            if j:
                tri.extend((a, b, a + 64))
            if j < 31:
                tri.extend((b, b + 64, a + 64))
    centers = [pos[0], pos[2], -pos[1]]
    primitive = dict(
        attributes=dict(
            POSITION=attr(np.array(normals) * 0.094 + centers, "VEC3", "<f4"),
            NORMAL=attr(normals, "VEC3", "<f4"),
        ),
        indices=attr(tri, "SCALAR", "<u4"),
        material=len(m["materials"]),
    )
    m["materials"].append(material(name, col, 0, 0.156))
    m["scenes"][m["scene"]]["nodes"].append(len(m["nodes"]))
    m["nodes"].append(dict(name=name, mesh=len(m["meshes"])))
    m["meshes"].append(dict(name=name, primitives=[primitive]))


def make(key, src, out):
    out.mkdir(parents=True, exist_ok=True)
    glb = src / "scene.raw.glb"
    target = out / "scene.raw.glb"
    if key == "flacon":
        m, body = product(*load(glb))
        a, b = [-1.19, -2.64, 1.08], [1.31, -2.50, 0.73]
        c = d = [0, -0.36, 0.476]
        lens = 43
        facts = dict(
            world=dict(color=[0.32, 0.38, 0.6], strength=0.41),
            lights=[
                panel("silk", [-1.15, -1.58, 1.49], [0.47, 1.44], 41, [1, 0.84, 0.65]),
                panel("strip", [1.08, -0.41, 0.85], [0.14, 1.35], 18, [0.6, 0.82, 1]),
                panel("rim", [-0.31, 0.54, 1.55], [0.71, 0.23], 24, [1, 0.86, 0.68]),
            ],
        )
    elif key == "grove":
        prepare.prepare(src, out)
        m, body = load(target)
        # Only environmental geometry. Remove duplicate child instances and shadow cards.
        roots = [i for i in m["scenes"][m["scene"]]["nodes"] if i < 14 or 17 <= i < 124]
        for i in roots:
            m["nodes"][i].pop("children", None)
        for i in range(15):
            mt = m["materials"][i]
            colour = mt["pbrMetallicRoughness"].get("baseColorTexture")
            finish = material(mt["name"], [1, 1, 1], 0, 0.78)
            if colour:
                finish["pbrMetallicRoughness"]["baseColorTexture"] = colour
            m["materials"][i] = finish
        # Extend the tree line with staggered copies of the source birches and understory.
        trees = [idx for idx in roots if 17 <= idx < 38 or idx in (87, 92, 99, 104, 107)]
        for dx, dy in [
            (-4.5, -4),
            (-4, 2),
            (-6, 7),
            (-8.3, -2),
            (-10.6, 4),
            (-12.8, -8),
            (-16, 0),
            (-18, 9),
        ]:
            for idx in trees:
                node = copy.deepcopy(m["nodes"][idx])
                x, h, z = node.get("translation", [0, 0, 0])
                node["translation"] = [x + dx, h, z - dy]
                node["name"] += f"-{len(m['nodes'])}"
                roots.append(len(m["nodes"]))
                m["nodes"].append(node)
        m["scenes"][m["scene"]]["nodes"] = roots
        a, b = [-0.46, -6.8, 2.31], [0.34, -1.5, 1.82]
        c, d = [-7.1, -2.06, 1.49], [-7.5, -0.34, 1.66]
        lens = 28
        facts = dict(
            world=dict(color=[0.42, 0.64, 0.94], strength=0.70), lights=[sun([-0.6, 0.61, -0.53], 3.25)]
        )
    elif key == "carom":
        prepare.prepare(src, out)
        m, data = load(target)
        body = bytearray(data)
        ball(m, body, "TrackedMesh", [-2.62, -2.95, 3.1205], [0.86, 0.017, 0.008])
        ball(m, body, "Ivory", [-1.3, -2.48, 3.1222], [0.87, 0.814, 0.71])
        ball(m, body, "Amber", [-0.48, -2.51, 3.1262], [0.98, 0.55, 0.013])
        a, b = [-2.0, -5.78, 4.03], [-1.18, -5.15, 3.79]
        c, d = [-2.12, -2.8, 3.17], [-0.94, -2.8, 3.17]
        lens = 40
        lights = [
            panel("key", [-2.55, -3.09, 4.94], [1.8, 0.64], 79, [1, 0.85, 0.61]),
            panel("fill", [0.12, -3.44, 4.46], [0.54, 1.4], 44, [0.69, 0.86, 1]),
            panel("rear", [-2.11, 0.5, 6.62], [2, 1.52], 220, [1, 0.81, 0.57]),
        ]
        for light in lights:
            light["kind"]["target"] = [-1.5, -2.8, 3.03]
        facts = dict(
            world=dict(color=[0.52, 0.65, 0.91], strength=0.58), lights=lights, translation=[2.2, 0, 0.0104]
        )
    else:
        raise ValueError(key)
    facts["camera"] = dict(position=a, lens_mm=lens, forward=[0, 1, 0])
    (out / "scene.json").write_text(json.dumps(facts))
    (out / "track.json").write_text(json.dumps([a, b, c, d]))
    m["buffers"][0]["byteLength"] = len(body)
    meta = json.dumps(m, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    target.write_bytes(
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(meta) + len(body), len(meta), 0x4E4F534A)
        + meta
        + struct.pack("<I4s", len(body), b"BIN\0")
        + body
    )
    return dict(
        source=src.parent.name,
        original=sha256(glb.read_bytes()).hexdigest(),
        inputs={f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file()},
    )


if __name__ == "__main__":
    manifest = {k: make(k, Path(sys.argv[1]) / v / "web", r / k) for k, v in sources.items()}
    (p / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
