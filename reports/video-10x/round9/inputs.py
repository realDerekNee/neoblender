"""Build both programs' shot inputs from three local OpenUniverse exports. No renderer."""

import json
import math
import struct
import sys
from pathlib import Path
from hashlib import sha256

here = Path(__file__).resolve().parent
work = here.parents[2] / ".experiment/r9"
sys.path.insert(0, str(here.parent / "production"))
import prepare  # noqa: E402

sources = {"pavilion": "barcelona-pavilion3", "washer": "eevee-archiviz", "traffic": "neon-town"}


def material(name, base, m, r):
    return dict(
        name=name,
        doubleSided=True,
        pbrMetallicRoughness=dict(baseColorFactor=[*base, 1], metallicFactor=m, roughnessFactor=r),
    )


def sun(direction, energy):
    return dict(
        id="sun",
        kind=dict(type="sun", direction=direction, angle_deg=2.0),
        color=[1, 0.865, 0.716],
        energy=energy,
    )


def panel(name, position, size, power, colour):
    return dict(
        id=name,
        kind=dict(type="area", position=position, target=[0, -0.42, 0.44], size=size),
        color=colour,
        energy=power,
    )


def studio(m, body):
    # Infinite-horizon sweep, one unindexed triangle list. Convert Z-up to glTF.
    arc = (
        [(-5.0, 0.0)]
        + [(0.45 + math.sin(i * math.pi / 40), 1 - math.cos(i * math.pi / 40)) for i in range(21)]
        + [(1.45, 4.0)]
    )

    def pt(x, p):
        return (x, p[1], -p[0])

    vertices = []
    for a, b in zip(arc, arc[1:]):
        vertices.extend([pt(-5, a), pt(5, a), pt(5, b), pt(-5, a), pt(5, b), pt(-5, b)])
    data = b"".join(struct.pack("<fff", *p) for p in vertices)
    m["bufferViews"].append(dict(buffer=0, byteOffset=len(body), byteLength=len(data), target=34962))
    m["accessors"].append(
        dict(
            bufferView=len(m["bufferViews"]) - 1,
            componentType=5126,
            count=len(vertices),
            type="VEC3",
            min=list(map(min, zip(*vertices))),
            max=list(map(max, zip(*vertices))),
        )
    )
    m["materials"].append(material("Cove", [0.183, 0.21, 0.27], 0, 0.58))
    m["meshes"].append(
        dict(
            name="Sweep",
            primitives=[
                dict(attributes=dict(POSITION=len(m["accessors"]) - 1), material=len(m["materials"]) - 1)
            ],
        )
    )
    m["nodes"].append(dict(mesh=len(m["meshes"]) - 1, name="Sweep"))
    m["scenes"][m["scene"]]["nodes"] = [
        next(i for i, a in enumerate(m["nodes"]) if a["name"] == "Washing-Machine"),
        len(m["nodes"]) - 1,
    ]
    return body + data


def compose(key, source, out):
    prepare.prepare(source, out)
    path = out / "scene.raw.glb"
    raw = path.read_bytes()
    n = struct.unpack_from("<I", raw, 12)[0]
    m = json.loads(raw[20 : 20 + n])
    body = raw[28 + n :]
    facts = {}
    if key == "pavilion":
        lens = 36
        a, b = [-23.4, -10.8, 2.20], [-19.8, -7.6, 1.85]
        c = d = [-3, -3.5, 1.65]
        # Keep stone albedo and relief. Replace packed ORM with daylight finishes.
        for i, mat in enumerate(m["materials"]):
            p = mat["pbrMetallicRoughness"]
            p.pop("metallicRoughnessTexture", None)
            p.update(metallicFactor=0, roughnessFactor=0.72)
            if i in (5, 7, 14, 16):
                colour, metal, rough = {
                    5: ([0.12, 0.23, 0.29], 0.45, 0.18),
                    7: ([0.72, 0.78, 0.82], 0.91, 0.23),
                    14: ([0.018, 0.025, 0.036], 0.1, 0.19),
                    16: ([0.04, 0.14, 0.17], 0.14, 0.145),
                }[i]
                m["materials"][i] = material(mat["name"], colour, metal, rough)
        facts.update(
            world=dict(color=[0.46, 0.64, 0.93], strength=0.67), lights=[sun([0.56, 0.57, -0.60], 3.35)]
        )
    elif key == "washer":
        lens = 48
        a, b = [-0.90, -2.68, 0.92], [0.85, -2.58, 0.66]
        c = d = [0, -0.40, 0.44]
        node = next(x for x in m["nodes"] if x["name"] == "Washing-Machine")
        node.pop("translation")
        node.pop("rotation")
        for i, col, metal, rough in [
            (7, [0.133, 0.25, 0.40], 0.82, 0.255),
            (8, [0.011, 0.017, 0.022], 0, 0.5),
            (9, [0.72, 0.78, 0.88], 1, 0.15),
            (10, [0.016, 0.039, 0.061], 0.42, 0.13),
            (11, [0.52, 0.59, 0.71], 0.8, 0.205),
        ]:
            m["materials"][i] = material(m["materials"][i]["name"], col, metal, rough)
        body = studio(m, body)
        facts.update(
            world=dict(color=[0.27, 0.36, 0.55], strength=0.52),
            lights=[
                panel("warm", [-1.20, -1.28, 1.55], [0.55, 1.45], 36, [1, 0.86, 0.72]),
                panel("strip", [1.1, -0.68, 0.86], [0.155, 1.52], 16, [0.68, 0.8, 1]),
                panel("top", [0.02, 0.36, 1.76], [0.83, 0.30], 19, [0.9, 0.96, 1]),
            ],
        )
    elif key == "traffic":
        lens = 36
        a, b = [5.6, 7.8, 3.45], [5.8, -4.2, 2.65]
        c, d = [-1.5, 14, 0.74], [-1.5, 2, 0.74]
        idx = next(x["mesh"] for x in m["nodes"] if x["name"] == "car")
        m["meshes"][idx]["name"] = "TrackedMesh"
        facts.update(
            world=dict(color=[0.16, 0.235, 0.44], strength=0.72),
            lights=[sun([-0.59, 0.49, -0.64], 1.48)],
            translation=[0, -12, 0],
        )
    else:
        raise ValueError(key)
    facts["camera"] = dict(position=a, lens_mm=lens, forward=[0, 1, 0])
    (out / "scene.json").write_text(json.dumps(facts))
    (out / "track.json").write_text(json.dumps([a, b, c, d]))
    m["buffers"][0]["byteLength"] = len(body)
    meta = json.dumps(m, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    path.write_bytes(
        struct.pack("<4sIIII", b"glTF", 2, 28 + len(meta) + len(body), len(meta), 0x4E4F534A)
        + meta
        + struct.pack("<I4s", len(body), b"BIN\0")
        + body
    )
    return dict(
        source=source.parent.name,
        original=sha256((source / "scene.raw.glb").read_bytes()).hexdigest(),
        inputs={f.name: sha256(f.read_bytes()).hexdigest() for f in sorted(out.iterdir()) if f.is_file()},
    )


if __name__ == "__main__":
    manifest = {
        k: compose(k, Path(sys.argv[1]) / folder / "web", work / k) for k, folder in sources.items()
    }
    (here / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
