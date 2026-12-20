"""Trace the illumination of shadow catchers without foreground geometry.

The denominator of a catcher ratio has to include the same sky, reflection
and indirect paths as the beauty trace. An unoccluded NEE sample alone is
not such a denominator. Build a compact, temporary view of the snapshot;
never consult Blender's reference image.
"""
import gzip
import json
import struct
import tempfile
from pathlib import Path

import numpy as np


def copy_block(source, dest, length, keep):
    while length:
        chunk = source.read(min(length, 1 << 20))
        if not chunk:
            raise ValueError("truncated shadow catcher geometry")
        if keep:
            dest.write(chunk)
        length -= len(chunk)


def isolate(folder, temp, spec):
    """Keep layer blocks, triangle streams, per-corner overlays and placements aligned."""
    result = dict(spec, blocks=[], layer_blocks=[], triangles=0, geometry_gzip=False,
                  instance_assets=[], extra_instances=0, curves=0, crypto_depth=0,
                  ao_distance=0, emissive_fields=[])
    offsets = [0]
    opener = gzip.open if spec.get("geometry_gzip") else open
    with (opener(folder/"geometry.bin", "rb") as src, (temp/"geometry.bin").open("wb") as dst,
          (folder/"overlay.bin").open("rb") as overlay, (temp/"overlay.bin").open("wb") as attrs):
        for block, row in zip(spec["blocks"], spec["layer_blocks"], strict=True):
            keep = bool(row["flags"] & 4)
            count = block[1]
            copy_block(src, dst, 96*count, keep)
            if len(block) > 2 and block[2]:
                copy_block(overlay, attrs, 12*count, keep)
            if keep:
                result["blocks"].append(block)
                result["layer_blocks"].append({k: v for k, v in row.items()
                                               if k not in ("projection", "deform", "first_triangle")})
                result["triangles"] += count
            offsets.append(len(result["blocks"]))
        if src.read(1) or overlay.read(1) or not result["triangles"]:
            raise ValueError("unexpected shadow catcher block layout")
    remap = {}
    for old, (first, end) in enumerate(spec.get("instance_assets", [])):
        if offsets[end] > offsets[first]:
            remap[old] = len(result["instance_assets"])
            result["instance_assets"].append([offsets[first], offsets[end]])
    if spec.get("extra_instances"):
        with (folder/"instances.bin").open("rb") as src, (temp/"instances.bin").open("wb") as dst:
            for _ in range(spec["extra_instances"]):
                chunk = src.read(52)
                if len(chunk) != 52:
                    raise ValueError("truncated instance transform")
                index, = struct.unpack_from("<I", chunk)
                if index >= len(spec["instance_assets"]):
                    raise ValueError("bad instance index")
                if index in remap:
                    dst.write(struct.pack("<I", remap[index]) + chunk[4:])
                    result["extra_instances"] += 1
            if src.read(1):
                raise ValueError("extra instance transforms")
    for pattern in ("attr*.bin", "attr*.rgba", "node*.rgba", "tiles*.tga", "map*.png", "*.hdr"):
        for path in folder.glob(pattern):
            (temp/path.name).symlink_to(path.resolve())
    (temp/"scene.json").write_text(json.dumps(result))
    return result


def baseline(folder, spec, job, dispatch):
    with tempfile.TemporaryDirectory(dir=folder, prefix=".catcher-") as name:
        temp = Path(name)
        solo = isolate(folder, temp, spec)
        dispatch(solo, dict(job, out=str(temp)), folder/"catcher.log")
        with (temp/"layer.nbf").open("rb") as f:
            magic, w, h, spp, count = struct.unpack("<4s4I", f.read(20))
            if (magic, w, h, spp, count) != (b"NBF3", spec["width"], spec["height"], job["spp"], 26):
                raise ValueError("unmatched shadow catcher film")
            def plane(i):
                f.seek(20 + (3+i)*w*h*12)
                return np.fromfile(f, "<f4", w*h*3).reshape(h, w, 3)
            coverage = plane(15)[..., 1:2]
            energy = plane(21)
        if not np.isfinite(energy).all() or not np.isfinite(coverage).all():
            raise ValueError("nonfinite shadow catcher baseline")
        np.savez(folder/"catcher.npz", energy=energy, coverage=coverage, spp=spp,
                 seed=job["seed"], frame=spec["frame"])


def response(folder, spec, spp, received, coverage):
    with np.load(folder/"catcher.npz", allow_pickle=False) as solo:
        energy, weight = solo["energy"], solo["coverage"]
        if (energy.shape != received.shape or weight.shape != coverage.shape
                or solo["frame"] != spec["frame"] or solo["spp"] != spp
                or solo["seed"] != spec["catcher_seed"] or not np.isfinite(energy).all()
                or not np.isfinite(weight).all()):
            raise ValueError("wrong catcher baseline")
    # Compare conditional radiances. Apply camera coverage only once when
    # combining the ratio with the neutral background.
    den = coverage * energy
    return np.divide(received * weight, den, out=np.ones_like(received), where=den > 1.e-8)
