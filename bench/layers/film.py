"""Develop the Metal film into Blender-style named scene-linear EXR channels."""

import json
import struct

import numpy as np
import OpenEXR


def murmur(name):
    """MurmurHash3_x86_32 seed 0, as used for Cryptomatte names."""

    def rot(x, bits):
        return ((x << bits) | (x >> (32 - bits))) & 0xFFFFFFFF

    def mix(x):
        return rot(x * 0xCC9E2D51 & 0xFFFFFFFF, 15) * 0x1B873593 & 0xFFFFFFFF

    data = name.encode("utf8")
    h = 0
    end = len(data) // 4 * 4
    for i in range(0, end, 4):
        h ^= mix(int.from_bytes(data[i : i + 4], "little"))
        h = (5 * rot(h, 13) + 0xE6546B64) & 0xFFFFFFFF
    h ^= mix(int.from_bytes(data[end:], "little")) ^ len(data)
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return h ^ (h >> 16)


def matte_bits(name):
    h = murmur(name)
    if ((h >> 23) & 255) in (0, 255):
        h ^= 1 << 23
    return h


def crypto(bins, identities, spp, prefix):
    depth, height, width, _ = bins.shape
    lut = np.zeros(len(identities) + 1, np.uint32)
    manifest = {}
    for name, idx in identities.items():
        lut[idx] = matte_bits(name)
        manifest[name] = f"{murmur(name):08x}"
    header = "cryptomatte/" + f"{murmur(prefix):08x}"[:7] + "/"
    meta = {
        header + "name": prefix,
        header + "hash": "MurmurHash3_32",
        header + "conversion": "uint32_to_float32",
        header + "manifest": json.dumps(manifest, ensure_ascii=False, separators=(",", ":")),
    }
    ranking = np.argsort(-bins[..., 1], axis=0, kind="stable")
    sorted_bins = np.take_along_axis(bins, ranking[..., None], axis=0)
    ids = lut[sorted_bins[..., 0].astype(int)].view(np.float32)
    weights = sorted_bins[..., 1] / spp
    passes = {}
    for i in range(0, depth, 2):
        rgba = np.zeros((height, width, 4), np.float32)
        rgba[..., 0], rgba[..., 1] = ids[i], weights[i]
        if i + 1 < depth:
            rgba[..., 2], rgba[..., 3] = ids[i + 1], weights[i + 1]
        passes[f"{prefix}{i // 2:02}"] = rgba
    return passes, meta


def vectors(p, obj, blocks, data):
    """Project each visible hit into the adjacent frames in film pixels."""
    h, w = p.shape[:2]
    result = np.zeros((h, w, 4), np.float32)
    rows = [d for b, d in zip(blocks, data, strict=True) for _ in range((b[1] + 65535) // 65536)]
    if not any("projection" in d for d in rows):
        return result
    indices = obj.astype(int) - 1
    valid = indices >= 0
    if not valid.any():
        return result
    matrices = np.array([d["projection"] for d in rows], np.float32)
    xyz = p[valid]
    xyzw = np.column_stack([xyz, np.ones(len(xyz), np.float32)])
    clip = np.einsum("nijk,nk->nij", matrices[indices[valid]], xyzw)
    uv = clip[..., :2] / np.maximum(clip[..., 3:], 1.0e-8) * [w * 0.5, h * 0.5]
    result[valid] = np.hstack([uv[:, 1] - uv[:, 0], uv[:, 0] - uv[:, 2]])
    return result


def develop(folder):
    spec = json.loads((folder / "scene.json").read_text())
    with (folder / "layer.nbf").open("rb") as f:
        magic, w, h, spp, count = struct.unpack("<4s4I", f.read(20))
        depth = spec.get("crypto_depth", 0)
        if (magic, w, h, count) != (b"NBF1", spec["width"], spec["height"], 23 + 3 * depth) or not spp:
            raise ValueError("wrong layer film layout")
        arr = np.fromfile(f, "<f4").reshape(count, h, w, 3)
    if not np.isfinite(arr).all():
        raise ValueError("nonfinite film")
    raw, albedo, guide = arr[:3]
    p = arr[3:]
    prefix = spec["view_layer"] + "."
    transparent = spec["film_transparent"]
    mask = np.clip(p[15, ..., 0:1], 0, 1) if transparent else np.ones((h, w, 1), np.float32)
    rgb = raw - p[0] if transparent else raw
    # Approximate direct-only catcher. The ratio is defined on lit receivers,
    # white elsewhere. Preserve raw transport planes for the energy audit.
    lit = p[19, ..., 0:1]
    fraction = np.divide(p[19, ..., 1:2], lit, out=np.ones_like(lit), where=lit > 0)
    catcher = p[15, ..., 1:2].clip(0, 1)
    caught = 1 - catcher * (1 - fraction)
    if transparent and np.any(catcher):
        rgb = rgb * (1 - catcher)
        mask = np.clip(mask - catcher * fraction, 0, 1)
    z = p[16, ..., 0:1]
    passes = {
        "Combined": np.concatenate((rgb, mask), axis=-1),
        "Env": p[0],
        "Emit": p[1],
        "VolumeDir": p[8],
        "VolumeInd": p[9],
        "Normal": p[13],
        "Position": p[14],
        "Depth": np.where(z > 0, z, 1.0e10),
        "IndexOB": p[16, ..., 1:2],
        "IndexMA": p[16, ..., 2:3],
        "Denoising Normal": guide,
        "Denoising Albedo": albedo,
        "Denoising Depth": np.linalg.norm(
            p[14] - np.array(spec["camera"]["position"], np.float32), axis=2, keepdims=True
        ),
        "Shadow Catcher": np.repeat(caught, 3, axis=2),
    }
    if any("projection" in row for row in spec["layer_blocks"]):
        passes["Vector"] = vectors(p[17], p[18, ..., 0], spec["blocks"], spec["layer_blocks"])
    for k, kind in enumerate(["Diff", "Gloss", "Trans"]):
        color = p[10 + k]
        passes[kind + "Col"] = color
        for i, tag in enumerate(["Dir", "Ind"]):
            energy = p[2 + 2 * k + i]
            passes[kind + tag] = np.divide(energy, color, out=np.zeros_like(energy), where=color > 0)
    result = {prefix + k: v for k, v in passes.items()}
    meta = {}
    if depth:
        for i, kind in enumerate(["Object", "Material", "Asset"]):
            matte, headers = crypto(
                p[20 + i * depth : 20 + (i + 1) * depth], spec["identities"][i], spp, prefix + "Crypto" + kind
            )
            result.update(matte)
            meta.update(headers)
    summed = p[:10].sum(axis=0)
    reconstructed = p[0] + p[1] + p[8] + p[9]
    for k in ["Diff", "Gloss", "Trans"]:
        reconstructed += (passes[k + "Dir"] + passes[k + "Ind"]) * passes[k + "Col"]
    report = {
        "spp": spp,
        "width": w,
        "height": h,
        "triangles": spec["triangles"],
        "layer": spec["view_layer"],
        "max_abs_residual": float(np.abs(raw - summed).max()),
        "max_abs_remodulated": float(np.abs(raw - reconstructed).max()),
        "crypto_overflow": float(p[19, ..., 2].sum()),
    }
    return result, meta, report


def channel_names(name, width):
    key = name.split(".")[-1]
    if key == "Vector":
        return "XYZW"
    if key in ("Normal", "Position", "Denoising Normal"):
        return "XYZ"
    if width == 1:
        return "X" if key.startswith("Index") else "Z"
    return "RGBA"[:width]


def write_exr(path, passes, headers=None):
    channels = {}
    for name, value in passes.items():
        if not np.isfinite(value).all():
            raise ValueError("nonfinite " + name)
        for i, char in enumerate(channel_names(name, value.shape[-1])):
            channels[name + "." + char] = np.ascontiguousarray(value[..., i], np.float32)
    OpenEXR.File(headers or {}, channels).write(str(path))


def read_exr(path):
    exr = OpenEXR.File(str(path), separate_channels=True)
    channels = exr.channels()
    result = {}
    for name, ch in channels.items():
        group, _, key = name.rpartition(".")
        result.setdefault(group, {})[key] = ch.pixels
    out = {}
    for name, g in result.items():
        order = next((c for c in ("RGBA", "XYZW", "rgba", "xyzw", "UV") if set(g) <= set(c)), sorted(g))
        out[name] = np.stack([g[c] for c in order if c in g], axis=-1).astype(np.float32)
    return out
