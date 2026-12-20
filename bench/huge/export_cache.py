"""Immutable streams for evaluated Blender projects. No dependency on bpy for tests."""

import ctypes as ct
import hashlib
import io
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from pathlib import Path

import numpy as np


def volume_texture_frame(mesh):
    """Generated mapping of the source mesh, in its local coordinates.

    A procedural volume is evaluated between the two boundary intersections.
    Its texture space stays attached to the source, even when subdivision or
    displacement changes the extents of the evaluated shell.
    """
    center = np.asarray(mesh.texspace_location, dtype=np.float32)
    radius = np.asarray(mesh.texspace_size, dtype=np.float32)
    if (
        center.shape != (3,)
        or radius.shape != (3,)
        or not (np.isfinite(center).all() and np.isfinite(radius).all())
    ):
        raise ValueError("invalid volume texture space")
    # The device maps a collapsed axis to the center of its texture.
    scale = np.divide(0.5, radius, where=radius != 0, out=np.zeros_like(radius))
    return [[*(center - radius).tolist(), 0.0], [*scale.tolist(), 0.0]]


def _platform_digest():
    if sys.platform == "darwin":
        try:
            digest = ct.CDLL(None).CC_SHA256
        except AttributeError:
            return None
        digest.argtypes = (ct.c_char_p, ct.c_uint32, ct.c_void_p)
        digest.restype = ct.c_void_p
        return digest
    return None


_sha256 = _platform_digest()


def image_digest(data):
    """Use the system implementation even under Blender's bundled Python."""
    if _sha256 and isinstance(data, bytes) and len(data) < 2**32:
        result = ct.create_string_buffer(32)
        if _sha256(data, len(data), result):
            return result.raw.hex()
    return hashlib.sha256(data).hexdigest()


def vector_block(vectors, *shape):
    """Stream fixed-size RNA vectors without retaining Python objects per knot."""
    scalars = chain.from_iterable(vectors)
    size = 1
    for dim in shape:
        size *= dim
    block = np.fromiter(scalars, dtype=np.float32, count=size)
    if next(scalars, None) is not None:
        raise ValueError("unexpected components in RNA vector block")
    return block.reshape(shape)


def rgba8(pixels, space, mode):
    """Pack finite byte-image RNA values, consuming the float input in small tiles."""
    rgba = pixels.reshape(-1, 4)
    out = np.zeros(((len(rgba) + 3) // 4 * 4, 4), np.uint8)
    premul = mode == "STRAIGHT" and space not in ("Non-Color", "Raw")
    for i in range(0, len(rgba), 65536):
        tile = rgba[i : i + 65536]
        if not np.isfinite(tile).all():
            raise ValueError("non-finite image")
        if mode == "NONE":
            tile[:, 3] = 1
        elif premul and np.min(tile[:, 3]) < 1:
            tile[:, :3] *= tile[:, 3:]
        np.clip(tile, 0, 1, out=tile)
        tile *= 255
        np.rint(tile, out=tile)
        out[i : i + len(tile)] = tile
    return out


def png_layout(data):
    # Non-interlaced byte images and binary grayscale masks. For 1-bit
    # masks the only possible intensity values are exactly 0 and 255.
    # Leave the HDR, 16-bit, indexed, grayscale-alpha and file paths to RNA.
    if (
        len(data) < 33
        or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        or not ((data[24] == 8 and data[25] in (0, 2, 6)) or data[24:26] == b"\x01\x00")
        or data[26:29] != b"\0\0\0"
    ):
        return None
    w, h = struct.unpack(">II", data[16:24])
    if not (0 < w <= 4096 and 0 < h <= 4096) or (w * h) % 4:
        return None
    return w, h, False


def decode_png(data, space, mode, dest):
    from PIL import Image

    with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
        if im.size != png_layout(data)[:2] or getattr(im, "is_animated", False):
            raise ValueError("unsupported packed PNG")
        raw = np.array(im.convert("RGBA"), dtype=np.uint8)[::-1].copy()
    if mode == "NONE":
        raw[:, :, 3] = 255
    if (
        mode == "STRAIGHT"
        and space not in ("Non-Color", "Raw")
        and raw[:, :, 3].min() < 255
    ):
        # The denominator is odd. No byte pair falls exactly on a rounding tie.
        for i in range(0, len(raw), 128):
            tile = raw[i : i + 128]
            tile[:, :, :3] = (
                tile[:, :, :3].astype(np.uint16) * tile[:, :, 3:] + 127
            ) // 255
    with dest.open("xb") as f:
        raw.tofile(f)


def write_array(dest, raw):
    with dest.open("xb") as f:
        raw.tofile(f)


class AtlasWriter:
    async_raw = False

    def __init__(self, path, version, base=None):
        self.path = Path(path)
        self.version = version
        self.index = {}
        self.hits = self.saved = self.written = 0
        self.read = self.pack = self.write = 0
        self.base = base
        self.pool = None
        self.tasks = []
        self.pngs = 0
        self.headers = {}
        self.previous = {}
        if base:
            self.previous = json.loads((base / "images.json").read_text())

    def layout(self, im):
        k = im.as_pointer()
        if k not in self.headers:
            layout = None
            if im.source == "FILE" and not im.is_dirty and len(im.packed_files) == 1:
                try:
                    import PIL.Image  # noqa: F401 - verify the extension loads in Blender
                except ImportError:
                    pass
                else:
                    layout = png_layout(im.packed_file.data)
            self.headers[k] = (layout or (*im.size, im.is_float), layout is not None)
        return self.headers[k][0]

    def store(self, im, space, w, h, packed, count, index, *, payload=None):
        # A changed file, changed decoding, edited pixels or generated input
        # always takes the RNA path. Never key a texture by name or mtime.
        key = None
        png = self.headers[im.as_pointer()][1]
        if im.source == "FILE" and not im.is_dirty and len(im.packed_files) == 1:
            if payload is None:
                data = im.packed_file.data
                digest = image_digest(data)
            else:
                data, digest = payload
            key = json.dumps(
                [
                    self.version,
                    digest,
                    "PNG" if png else im.file_format,
                    w,
                    h,
                    space,
                    im.alpha_mode,
                    packed,
                ]
            )
        dest = self.path / f"node{index}.rgba"
        if key:
            self.index[key] = index
            prior = self.previous.get(key)
            if type(prior) is int and prior >= 0:
                src = self.base / f"node{prior}.rgba"
                if (
                    src.is_file()
                    and not src.is_symlink()
                    and src.stat().st_size == 16 * count
                ):
                    os.link(src, dest)
                    self.hits += 1
                    self.saved += 16 * count
                    return
        if png:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=4)
            if len(self.tasks) >= 6:
                self.tasks.pop(0).result()
            self.tasks.append(
                self.pool.submit(decode_png, data, space, im.alpha_mode, dest)
            )
            self.pngs += 1
            self.written += 16 * count
            return
        t = time.perf_counter()
        values = np.empty(w * h * 4, np.float32)
        im.pixels.foreach_get(values)
        t1 = time.perf_counter()
        if packed:
            raw = rgba8(values, space, im.alpha_mode)
        else:
            if not im.is_float:
                raise ValueError("native atlas requires byte packing")
            if not np.isfinite(values).all():
                raise ValueError("non-finite float image")
            if im.alpha_mode == "NONE":
                values[3::4] = 1
            raw = values
        t2 = time.perf_counter()
        # RNA has already copied the pixels into a private array. The
        # writer owns that storage, never the image or a Blender pointer.
        if self.async_raw and raw.nbytes <= 128 << 20:
            if self.pool is None:
                self.pool = ThreadPoolExecutor(max_workers=2)
            while len(self.tasks) >= 2:
                self.tasks.pop(0).result()
            self.tasks.append(self.pool.submit(write_array, dest, raw))
        else:
            write_array(dest, raw)
        self.read += t1 - t
        self.pack += t2 - t1
        self.write += time.perf_counter() - t2
        self.written += raw.nbytes

    def finish(self):
        if self.pool:
            self.pool.shutdown()
            for task in self.tasks:
                task.result()
        (self.path / "images.json").write_text(json.dumps(self.index))
        return {k: v for k, v in vars(self).items() if isinstance(v, (int, float))}


def material_inputs(m):
    """A scalar edit can change code, but must not require different vertex streams."""
    g = m["node_graph"]
    return json.dumps(
        [
            m["channels"],
            g["attribute"],
            g["uv_name"],
            g["original_coordinates"],
            "MikkTSpace" in g["needs"],
        ]
    )


def patch_scene(scene, camera, lights, materials):
    """Return the changed records only, with the original binding order."""
    delta = {}
    if scene["camera"] != camera:
        delta["camera"] = camera
    if len(scene["lamps"]) != len(lights):
        raise ValueError("lamp set changed, capture again")
    for i, (old, new) in enumerate(zip(scene["lamps"], lights)):
        if old != new:
            delta.setdefault("lamps", {})[str(i)] = new
    found = set()
    for i, m in enumerate(scene["materials"]):
        if m["name"] not in materials:
            continue
        found.add(m["name"])
        new = materials[m["name"]].copy()
        if material_inputs(m) != material_inputs(new):
            raise ValueError("material dependencies changed, capture again")
        for key in ("node_instance", "node_attr"):
            if key in m:
                new[key] = m[key]
        if new != m:
            delta.setdefault("materials", {})[str(i)] = new
    if found != materials.keys():
        raise ValueError("unbound material")
    return delta


def placement_edits(base, assets, locations):
    """Sparse translation columns for all material bindings of a static mesh."""
    ids = {}
    for key, record in enumerate(assets):
        if record["name"] in locations and not record["stride"]:
            ids[key] = record["name"]
    if set(ids.values()) != locations.keys():
        raise ValueError("unbound geometry")
    transforms = np.memmap(base / "instances.bin", dtype="<f4", mode="r").reshape(
        -1, 16
    )
    changed = {}
    # Every selected non-instanced asset has exactly one placement.
    selected = np.flatnonzero(np.isin(transforms[:, 12], list(ids)))
    if sorted(transforms[selected, 12].tolist()) != sorted(ids):
        raise ValueError("multiplaced object, capture again")
    for i in selected:
        row = transforms[i]
        value = np.asarray(locations[ids[int(row[12])]], np.float32)
        if value.shape != (3,) or not np.isfinite(value).all():
            raise ValueError("invalid transform")
        if not np.array_equal(value, row[9:12]):
            changed[str(i)] = value.tolist()
    return changed


def link_snapshot(base, dest, delta):
    """Write only changed records. The base files are sealed on successful capture."""
    files = [
        base / (name + ".bin")
        for name in ("instances", "corners", "channels", "points", "roots", "arcs")
    ]
    files.extend(base.glob("*.rgba"))
    size = 0
    for f in files:
        if not f.is_file() or f.is_symlink():
            raise ValueError("bad stream")
        os.link(f, dest / f.name)
        size += f.stat().st_size
    os.link(base / "native.json", dest / "native.json")
    payload = json.dumps(delta, allow_nan=False, separators=(",", ":")).encode()
    with (dest / "delta.json").open("xb") as f:
        f.write(payload)
    return {
        "linked": len(files),
        "reused_bytes": size,
        "delta_bytes": len(payload),
        "placements": len(delta.get("locations", {})),
        "camera": "camera" in delta,
        "lights": len(delta.get("lamps", {})),
        "materials": len(delta.get("materials", {})),
    }
