"""Before gltfpack: every mesh on a quantization grid that suits its size, and no triangles without area.

gltfpack quantizes the positions of all meshes on one grid in their own local units, as fine as the widest mesh
allows. Scenes put together from assets modelled at different scales pay for it: Classroom has a cable 331 local
units long (scaled down by its object), which made the grid 12.6 mm in the room for the small props, pencils and
book pages among them. 44% of its triangles collapsed to no area, hundreds of them in one point.

`regrid` moves each mesh to its own origin and scales it by a power of two, undone on its node, so that
- the step is the same everywhere in the scene (the largest object's size / 2^bits), and
- a mesh is at least MIN_STEPS steps wide, however small it is.
Then it drops the triangles that have no area on that grid: nothing sees them, and a path tracer's BVH ends up with
leaves it can't split. Standard library only, like pack.py.
"""
import json
import math
import struct
from array import array

MIN_STEPS = 4096
_CT = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}


def read_glb(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"glTF":
        raise ValueError(f"{path} is not a GLB")
    n = struct.unpack("<I", data[12:16])[0]
    gltf = json.loads(data[20:20 + n])
    return gltf, bytearray(data[20 + n + 8:]) if len(data) > 20 + n else bytearray()


def write_glb(path, gltf, blob):
    blob.extend(b"\0" * (-len(blob) % 4))
    if gltf.get("buffers"):
        gltf["buffers"][0]["byteLength"] = len(blob)
    text = json.dumps(gltf, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(text) + 8 + len(blob)))
        f.write(struct.pack("<I4s", len(text), b"JSON") + text)
        f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)


def _span(gltf, i, width):
    """Where accessor i's elements are in the binary: (offset, stride, count, array type, bytes per number)."""
    a = gltf["accessors"][i]
    v = gltf["bufferViews"][a["bufferView"]]
    t, size = _CT[a["componentType"]]
    return v.get("byteOffset", 0) + a.get("byteOffset", 0), v.get("byteStride") or size * width, a["count"], t, size


def _read(gltf, blob, i, width):
    off, stride, count, t, size = _span(gltf, i, width)
    if stride == size * width:
        return array(t, bytes(blob[off:off + stride * count]))
    out = array(t)
    for k in range(count):
        out.frombytes(bytes(blob[off + k * stride:off + k * stride + size * width]))
    return out


def _write(gltf, blob, i, width, values):
    off, stride, count, _, size = _span(gltf, i, width)
    raw = values.tobytes()
    if stride == size * width:
        blob[off:off + len(raw)] = raw
        return
    w = size * width
    for k in range(count):
        blob[off + k * stride:off + k * stride + w] = raw[k * w:(k + 1) * w]


def _scale_of(node):
    if "matrix" in node:
        m = node["matrix"]
        return max(math.hypot(*m[c * 4:c * 4 + 3]) for c in range(3))
    return max((abs(s) for s in node.get("scale", (1, 1, 1))), default=1.0)


def _rotate(q, v):
    x, y, z, w = q
    # v + 2w(q x v) + 2 q x (q x v)
    cx, cy, cz = y * v[2] - z * v[1], z * v[0] - x * v[2], x * v[1] - y * v[0]
    dx, dy, dz = y * cz - z * cy, z * cx - x * cz, x * cy - y * cx
    return [v[0] + 2 * (w * cx + dx), v[1] + 2 * (w * cy + dy), v[2] + 2 * (w * cz + dz)]


def regrid(gltf, blob, bits=16):
    """Changes gltf and blob in place. Returns what it did, for the log."""
    nodes, meshes = gltf.get("nodes", []), gltf.get("meshes", [])
    levels = 2 ** bits - 1
    # The largest scale each mesh is placed at.
    placed = {}
    parents = {c for n in nodes for c in n.get("children", [])}
    stack = [(i, 1.0) for i in range(len(nodes)) if i not in parents]
    while stack:
        i, s = stack.pop()
        n = nodes[i]
        s *= _scale_of(n)
        if "mesh" in n:
            placed[n["mesh"]] = max(placed.get(n["mesh"], 0.0), s)
        stack.extend((c, s) for c in n.get("children", []))
    skinned = {n["mesh"] for n in nodes if "mesh" in n and "skin" in n}

    def fixed(mi):
        return mi in skinned or any("POSITION" in t for p in meshes[mi]["primitives"] for t in p.get("targets", []))

    # Meshes that share a position accessor (one mesh, other materials) move together.
    group, by_accessor = list(range(len(meshes))), {}

    def root(i):
        while group[i] != i:
            i = group[i]
        return i

    for mi, m in enumerate(meshes):
        for p in m["primitives"]:
            a = p["attributes"].get("POSITION")
            if a is not None:
                group[root(mi)] = root(by_accessor.setdefault(a, mi))
    groups = {}
    for mi in range(len(meshes)):
        groups.setdefault(root(mi), []).append(mi)

    info = {}
    for r, members in groups.items():
        accs = sorted({p["attributes"]["POSITION"] for mi in members for p in meshes[mi]["primitives"]
                       if "POSITION" in p["attributes"]})
        if not accs:
            continue
        lo = [min(gltf["accessors"][a]["min"][k] for a in accs) for k in range(3)]
        hi = [max(gltf["accessors"][a]["max"][k] for a in accs) for k in range(3)]
        size = max(h - l for l, h in zip(lo, hi))
        world = size * max((placed.get(mi, 0.0) for mi in members), default=0.0)
        float_ok = all(gltf["accessors"][a]["componentType"] == 5126 for a in accs)
        info[r] = {"accs": accs, "lo": lo, "hi": hi, "size": size, "world": world,
                   "fixed": not float_ok or size <= 0 or any(fixed(mi) for mi in members)}
    if not info:
        return {}
    widest = max(g["world"] for g in info.values()) or 1.0

    # Every mesh around its own origin, its widest side at `rel` of the grid (halved at most by the power of two).
    animated = {c["target"].get("node") for a in gltf.get("animations", []) for c in a["channels"]}
    move = {}
    for r, g in info.items():
        if g["fixed"]:
            continue
        rel = max(g["world"] / widest, 2.0 * MIN_STEPS / levels)
        f = 2.0 ** math.floor(math.log2(rel / g["size"]))
        c = [(l + h) / 2 for l, h in zip(g["lo"], g["hi"])]
        for a in g["accs"]:
            v = _read(gltf, blob, a, 3)
            for k in range(3):
                ck = c[k]
                v[k::3] = array("f", [(x - ck) * f for x in v[k::3]])
            _write(gltf, blob, a, 3, v)
            gltf["accessors"][a]["min"] = [min(v[k::3]) for k in range(3)]
            gltf["accessors"][a]["max"] = [max(v[k::3]) for k in range(3)]
        for mi in groups[r]:
            move[mi] = (c, f)
    for i in range(len(nodes)):
        n = nodes[i]
        if n.get("mesh") not in move:
            continue
        c, f = move[n["mesh"]]
        if n.get("children") or i in animated or "matrix" in n:
            # Its children, or its animation, must not take the change: the mesh goes one node further down.
            child = {"mesh": n.pop("mesh"), "translation": list(c), "scale": [1 / f] * 3}
            if "extras" in n:
                child["extras"] = n["extras"]
            n["children"] = n.get("children", []) + [len(nodes)]
            nodes.append(child)
            continue
        s = n.get("scale", [1, 1, 1])
        t = _rotate(n.get("rotation", [0, 0, 0, 1]), [a * b for a, b in zip(s, c)])
        n["translation"] = [a + b for a, b in zip(n.get("translation", [0, 0, 0]), t)]
        n["scale"] = [a / f for a in s]

    # The grid gltfpack will use: the bounds of all positions together.
    accs = {a for g in info.values() for a in g["accs"]}
    lo = [min(gltf["accessors"][a]["min"][k] for a in accs) for k in range(3)]
    extent = max(max(gltf["accessors"][a]["max"][k] for a in accs) - lo[k] for k in range(3)) or 1.0
    grids, dropped, total = {}, 0, 0

    def grid(a):
        if a not in grids:
            v = _read(gltf, blob, a, 3)
            k = levels / extent
            grids[a] = [[int((x - lo[j]) * k + 0.5) for x in v[j::3]] for j in range(3)]
        return grids[a]

    for m in meshes:
        keep = []
        for p in m["primitives"]:
            a = p["attributes"].get("POSITION")
            if p.get("mode", 4) != 4 or "indices" not in p or a is None or gltf["accessors"][a]["componentType"] != 5126:
                keep.append(p)
                continue
            x, y, z = grid(a)
            idx = _read(gltf, blob, p["indices"], 1)
            out = array(idx.typecode)
            for t in range(0, len(idx) - 2, 3):
                i, j, k = idx[t], idx[t + 1], idx[t + 2]
                ax, ay, az = x[j] - x[i], y[j] - y[i], z[j] - z[i]
                bx, by, bz = x[k] - x[i], y[k] - y[i], z[k] - z[i]
                if ay * bz != az * by or az * bx != ax * bz or ax * by != ay * bx:
                    out.extend((i, j, k))
            total += len(idx) // 3
            if len(out) == len(idx):
                keep.append(p)
                continue
            dropped += (len(idx) - len(out)) // 3
            if not out:
                continue
            blob.extend(b"\0" * (-len(blob) % 4))
            raw = out.tobytes()
            gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), "target": 34963})
            blob.extend(raw)
            gltf["accessors"].append({"bufferView": len(gltf["bufferViews"]) - 1, "type": "SCALAR", "count": len(out),
                                      "componentType": gltf["accessors"][p["indices"]]["componentType"]})
            p["indices"] = len(gltf["accessors"]) - 1
            keep.append(p)
        m["primitives"] = keep
    empty = {i for i, m in enumerate(meshes) if not m["primitives"]}
    if empty:
        for n in nodes:
            if n.get("mesh") in empty:
                del n["mesh"]
        # glTF wants a primitive in every mesh: the ones nothing uses any more go, the rest are renumbered.
        new = {old: k for k, old in enumerate(i for i in range(len(meshes)) if i not in empty)}
        gltf["meshes"] = [m for i, m in enumerate(meshes) if i not in empty]
        for n in nodes:
            if "mesh" in n:
                n["mesh"] = new[n["mesh"]]
    return {"triangles": total, "zero_area": dropped, "step": widest / levels, "regridded": len(move)}


def regrid_file(src, dest, bits=16):
    gltf, blob = read_glb(src)
    stats = regrid(gltf, blob, bits)
    write_glb(dest, gltf, blob)
    return stats


def fold(gltf):
    """The node `regrid` adds under a part, and the one gltfpack adds under that, as one: OGIVE's 465 parts came out as
    1,395 nodes instead of 930, and a phone's longest step was 41-48 ms instead of 33-38. Returns how many went."""
    nodes, gone = gltf["nodes"], {}
    for i, outer in enumerate(nodes):
        if set(outer) - {"translation", "scale", "children", "extras"} or len(outer.get("children", ())) != 1:
            continue
        inner = nodes[outer["children"][0]]
        if set(inner) - {"translation", "scale", "mesh"} or "mesh" not in inner:
            continue
        t, s = outer.get("translation", [0, 0, 0]), outer.get("scale", [1, 1, 1])
        inner["translation"] = [a + b * c for a, b, c in zip(t, s, inner.get("translation", [0, 0, 0]))]
        inner["scale"] = [a * b for a, b in zip(s, inner.get("scale", [1, 1, 1]))]
        if "extras" in outer:
            inner["extras"] = outer["extras"]
        gone[i] = outer["children"][0]
    targets = [c["target"] for a in gltf.get("animations", ()) for c in a["channels"] if "node" in c["target"]]
    for t in targets:  # an animated node stays itself
        if t["node"] in gone:
            raise ValueError(f"node {t['node']} moves and can't be folded")
    keep = [i for i in range(len(nodes)) if i not in gone]
    place = {old: new for new, old in enumerate(keep)}
    for holder in nodes:
        if "children" in holder:
            holder["children"] = [place[gone.get(i, i)] for i in holder["children"]]
    for scene in gltf.get("scenes", ()):
        scene["nodes"] = [place[gone.get(i, i)] for i in scene.get("nodes", ())]
    for t in targets:
        t["node"] = place[t["node"]]
    gltf["nodes"] = [nodes[i] for i in keep]
    return len(gone)


def fold_file(path):
    gltf, blob = read_glb(path)
    n = fold(gltf)
    if n:
        write_glb(path, gltf, blob)
    return n
