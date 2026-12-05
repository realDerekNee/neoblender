"""Minimal, dependency-free (numpy only) glTF 2.0 / .glb reader for scoring.

Returns world-space triangle soups in Blender/HyperBlend convention (Z up, meters) at the rest pose:
node hierarchy (TRS or matrix), multi-primitive meshes, shared meshes, EXT_mesh_gpu_instancing,
skins at rest (sum of w * jointWorld * inverseBind), normalized/quantized accessors and sparse
accessors. Lights/cameras are not meshes and are ignored. Animations are only *counted* here
(motion is scored from each tool's native evaluator, see facts.py / README).
"""

import base64
import json
import struct

import numpy as np

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
# glTF (Y up) -> Blender (Z up): (x, y, z) -> (x, -z, y)
_YUP_TO_ZUP = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.float64)


class GlbError(Exception):
    pass


def _load(path):
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"glTF":
        if len(data) < 20:
            raise GlbError("truncated glb header")
        _, _, total = struct.unpack("<III", data[:12])
        off = 12
        js, binc = None, None
        while off + 8 <= min(total, len(data)):
            clen, ctype = struct.unpack("<II", data[off:off + 8])
            chunk = data[off + 8:off + 8 + clen]
            if ctype == 0x4E4F534A:
                js = json.loads(chunk.decode("utf-8"))
            elif ctype == 0x004E4942:
                binc = chunk
            off += 8 + clen
        if js is None:
            raise GlbError("glb without JSON chunk")
        return js, binc
    return json.loads(data.decode("utf-8")), None


def _buffers(gl, binc):
    out = []
    for i, b in enumerate(gl.get("buffers", [])):
        uri = b.get("uri")
        if uri is None:
            if binc is None:
                raise GlbError("buffer without uri and no BIN chunk")
            out.append(binc)
        elif uri.startswith("data:"):
            out.append(base64.b64decode(uri.split(",", 1)[1]))
        else:
            raise GlbError("external buffer uri not supported: " + uri[:60])
    return out


def _accessor(gl, bufs, idx):
    acc = gl["accessors"][idx]
    n = acc["count"]
    nc = _NC[acc["type"]]
    dt = np.dtype(_CT[acc["componentType"]])
    if "bufferView" in acc:
        bv = gl["bufferViews"][acc["bufferView"]]
        raw = bufs[bv["buffer"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        stride = bv.get("byteStride", 0) or dt.itemsize * nc
        if stride == dt.itemsize * nc:
            arr = np.frombuffer(raw, dtype=dt, count=n * nc, offset=start).reshape(n, nc)
        else:
            arr = np.empty((n, nc), dtype=dt)
            for i in range(n):
                arr[i] = np.frombuffer(raw, dtype=dt, count=nc, offset=start + i * stride)
        arr = arr.astype(np.float64)
    else:
        arr = np.zeros((n, nc), dtype=np.float64)
    if acc.get("normalized") and dt.kind in "iu":
        info = np.iinfo(dt)
        arr = np.maximum(arr / info.max, -1.0)
    sp = acc.get("sparse")
    if sp:
        cnt = sp["count"]
        ii = sp["indices"]
        ibv = gl["bufferViews"][ii["bufferView"]]
        idt = np.dtype(_CT[ii["componentType"]])
        ind = np.frombuffer(bufs[ibv["buffer"]], dtype=idt, count=cnt,
                            offset=ibv.get("byteOffset", 0) + ii.get("byteOffset", 0)).astype(np.int64)
        vv = sp["values"]
        vbv = gl["bufferViews"][vv["bufferView"]]
        vals = np.frombuffer(bufs[vbv["buffer"]], dtype=dt, count=cnt * nc,
                             offset=vbv.get("byteOffset", 0) + vv.get("byteOffset", 0)).reshape(cnt, nc).astype(np.float64)
        arr = arr.copy()
        arr[ind] = vals
    return arr


def _quat_to_m3(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _local(node):
    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    M = np.eye(4)
    s = node.get("scale", [1, 1, 1])
    r = node.get("rotation", [0, 0, 0, 1])
    t = node.get("translation", [0, 0, 0])
    M[:3, :3] = _quat_to_m3(r) * np.array(s, dtype=np.float64)[None, :]
    M[:3, 3] = t
    return M


def _prim_tris(gl, bufs, prim):
    mode = prim.get("mode", 4)
    if "POSITION" not in prim.get("attributes", {}):
        return None, None
    V = _accessor(gl, bufs, prim["attributes"]["POSITION"])[:, :3]
    if "indices" in prim:
        I = _accessor(gl, bufs, prim["indices"]).astype(np.int64).ravel()
    else:
        I = np.arange(len(V), dtype=np.int64)
    if mode == 4:
        F = I[: len(I) // 3 * 3].reshape(-1, 3)
    elif mode == 5:  # strip
        F = np.array([[I[i], I[i + 1], I[i + 2]] if i % 2 == 0 else [I[i + 1], I[i], I[i + 2]]
                      for i in range(len(I) - 2)], dtype=np.int64).reshape(-1, 3)
    elif mode == 6:  # fan
        F = np.array([[I[0], I[i], I[i + 1]] for i in range(1, len(I) - 1)], dtype=np.int64).reshape(-1, 3)
    else:
        return None, None  # points / lines carry no volume
    return V, F


def read_glb(path):
    """-> dict(meshes=[(name, V(n,3) world Z-up, F(m,3))], n_mesh_nodes, n_animation_channels, extensions)."""
    gl, binc = _load(path)
    bufs = _buffers(gl, binc)
    nodes = gl.get("nodes", [])
    scenes = gl.get("scenes", [])
    roots = scenes[gl.get("scene", 0)]["nodes"] if scenes else [i for i in range(len(nodes))
                                                                 if not any(i in n.get("children", []) for n in nodes)]
    world = [None] * len(nodes)
    stack = [(r, _YUP_TO_ZUP) for r in roots]
    seen = set()
    while stack:
        ni, parent = stack.pop()
        if ni in seen:
            continue  # cycle guard
        seen.add(ni)
        W = parent @ _local(nodes[ni])
        world[ni] = W
        for c in nodes[ni].get("children", []):
            stack.append((c, W))

    mesh_cache = {}
    out = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node or world[ni] is None:
            continue
        mi = node["mesh"]
        if mi not in mesh_cache:
            prims = []
            for prim in gl["meshes"][mi].get("primitives", []):
                V, F = _prim_tris(gl, bufs, prim)
                if V is not None and len(F):
                    prims.append((prim, V, F))
            mesh_cache[mi] = prims
        name = node.get("name") or gl["meshes"][mi].get("name") or f"node{ni}"
        mats = [world[ni]]
        inst = node.get("extensions", {}).get("EXT_mesh_gpu_instancing")
        if inst:
            at = inst.get("attributes", {})
            cnt = None
            T = R = S = None
            if "TRANSLATION" in at:
                T = _accessor(gl, bufs, at["TRANSLATION"])
                cnt = len(T)
            if "ROTATION" in at:
                R = _accessor(gl, bufs, at["ROTATION"])
                cnt = len(R)
            if "SCALE" in at:
                S = _accessor(gl, bufs, at["SCALE"])
                cnt = len(S)
            mats = []
            for k in range(cnt or 0):
                L = np.eye(4)
                L[:3, :3] = _quat_to_m3(R[k] if R is not None else [0, 0, 0, 1]) * (S[k] if S is not None else 1.0)
                if T is not None:
                    L[:3, 3] = T[k]
                mats.append(world[ni] @ L)
        skin = gl["skins"][node["skin"]] if "skin" in node and gl.get("skins") else None
        for prim, V, F in mesh_cache[mi]:
            if skin is not None and "JOINTS_0" in prim["attributes"] and "WEIGHTS_0" in prim["attributes"]:
                J = _accessor(gl, bufs, prim["attributes"]["JOINTS_0"]).astype(np.int64)
                Wt = _accessor(gl, bufs, prim["attributes"]["WEIGHTS_0"])
                joints = skin["joints"]
                if "inverseBindMatrices" in skin:
                    ibm = _accessor(gl, bufs, skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
                else:
                    ibm = np.tile(np.eye(4), (len(joints), 1, 1))
                # joint world matrices are in Z-up world; skinned positions are in glTF world -> convert once
                JM = np.stack([(world[j] if world[j] is not None else np.eye(4)) @ ibm[k] for k, j in enumerate(joints)])
                Vh = np.c_[V, np.ones(len(V))]
                acc = np.zeros((len(V), 4))
                wsum = Wt.sum(axis=1, keepdims=True)
                wsum[wsum == 0] = 1.0
                for c in range(4):
                    acc += (Wt[:, c:c + 1] / wsum) * np.einsum("nij,nj->ni", JM[J[:, c]], Vh)
                out.append((name, acc[:, :3], F))
                continue
            for M in mats:
                Vw = V @ M[:3, :3].T + M[:3, 3]
                out.append((name, Vw, F))
    n_chan = sum(len(a.get("channels", [])) for a in gl.get("animations", []))
    return {"meshes": out, "n_mesh_nodes": sum(1 for n in nodes if "mesh" in n),
            "n_animation_channels": n_chan, "extensions": gl.get("extensionsUsed", [])}
