"""Per-frame immutable texture pages and ordered, bounded geometry writes.

The byte-image path is adapted from huge-scenes be3dedc, bench/huge/export_cache.py.
Keep only the current .blend frame live. Worker threads receive owned byte
buffers, never RNA handles, following first-frame's parallel_geometry.py.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import io
import os
import struct
import numpy as np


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
    # Only ordinary 8-bit, noninterlaced packed Blender byte images.
    # Leave the HDR, 16-bit, indexed, grayscale-alpha and file paths to RNA.
    if (
        len(data) < 33
        or data[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
        or data[24] != 8
        or data[25] not in (0, 2, 6)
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


class Pages:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir()
        self.index = {}
        self.hits = self.saved = self.misses = 0

    def store(self, im, packed, dest):
        size = tuple(im.size)
        space = im.colorspace_settings.name
        mode = im.alpha_mode
        # Original image datablocks remain live throughout one fixed frame.
        key = (im.original.as_pointer(), size, im.is_float, space, mode, packed)
        reusable = im.source == "FILE" and not im.is_dirty
        if reusable and key in self.index:
            src = self.index[key]
            self.hits += 1
            self.saved += src.stat().st_size
            os.link(src, dest)
            return
        if not packed and not im.is_float:
            raise ValueError("unpacked byte image needs the standard float conversion")
        self.misses += 1
        decoded = False
        if reusable and packed and len(im.packed_files) == 1:
            data = im.packed_file.data
            if png_layout(data) == (*size, False):
                try:
                    decode_png(data, space, mode, dest)
                    decoded = True
                except ImportError:
                    pass  # Blender builds without Pillow retain the RNA path.
        if not decoded:
            pixels = np.empty(4 * size[0] * size[1], np.float32)
            im.pixels.foreach_get(pixels)
            if packed:
                pixels = rgba8(pixels, space, mode)
            elif not np.isfinite(pixels).all():
                raise ValueError("nonfinite float texture")
            elif mode == "NONE":
                pixels[3::4] = 1
            with dest.open("xb") as f:
                pixels.tofile(f)
        if reusable:
            page = self.directory / str(len(self.index))
            os.link(dest, page)
            self.index[key] = page


class GeometryWriter:
    """Overlap deflate with RNA iteration. Preserve the single gzip stream
    and its uncompressed offsets used by the displacement patcher.
    """
    def __init__(self, path, budget=48 << 20):
        self.output = gzip.open(path, "xb", compresslevel=1)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.budget = budget
        self.pending = deque()
        self.buffered = self.position = 0

    def __enter__(self):
        return self

    def drain(self):
        size, result = self.pending.popleft()
        self.buffered -= size
        if result.result() != size:
            raise IOError("short write to geometry stream")

    def write(self, data):
        data = memoryview(data).cast("B")
        for offset in range(0, len(data), self.budget):
            chunk = data[offset:offset + self.budget]
            while self.pending and (self.buffered + len(chunk) > self.budget or len(self.pending) >= 32):
                self.drain()
            owned = bytes(chunk)
            self.pending.append((len(owned), self.worker.submit(self.output.write, owned)))
            self.buffered += len(owned)
            self.position += len(owned)
        return len(data)

    def tell(self):
        return self.position

    def __exit__(self, *_):
        try:
            while self.pending:
                self.drain()
        finally:
            self.worker.shutdown()
            self.output.close()

class DirectMesh:
    """One bounded, anonymous corner array. Expose only the populated prefix."""

    def __init__(self, triangles=6_000_000):
        import mmap
        self.data = mmap.mmap(-1, triangles * 96)
        self.length = None

    def seal(self):
        end = self.data.tell()
        if end % 96 or self.length is not None:
            raise ValueError("invalid direct mesh")
        self.length = end

    def edit(self, offset, count):
        if (offset < 0 or offset % 96 or count <= 0 or offset + count * 96 > self.length):
            raise ValueError("displacement outside populated mesh")
        return np.ndarray((count, 3, 8), dtype="<f4", buffer=self.data, offset=offset)

    def copy_to(self, writer):
        with memoryview(self.data)[:self.length] as data:
            for i in range(0, len(data), 1 << 20):
                page = data[i:i+(1 << 20)]
                if writer.write(page) != len(page):
                    raise IOError("short geometry write")

    def close(self):
        self.data.close()


class CaptureBuffers:
    """Delay placement writes and avoid a second on-disk mesh during displacement.

    Each stream can spill to the current job directory for larger scenes.
    No persistent input cache or cross-frame reuse.
    """
    def __init__(self, folder, limit=256 << 20, *, direct=False):
        from tempfile import SpooledTemporaryFile
        self.folder = folder
        self.direct = DirectMesh() if direct else None
        self.mesh = None if direct else SpooledTemporaryFile(max_size=limit, dir=folder)
        self.placements = SpooledTemporaryFile(max_size=limit, dir=folder)

    def source(self):
        self.mesh.seek(0)
        return self.mesh

    def displaced(self):
        from tempfile import SpooledTemporaryFile
        return SpooledTemporaryFile(max_size=256 << 20, dir=self.folder)

    def publish(self, displaced, instances, retain=False):
        import shutil

        def copy(stream, name):
            length = stream.seek(0, io.SEEK_END)
            stream.seek(0)
            with (self.folder / name).open("xb") as out:
                shutil.copyfileobj(stream, out, 1 << 20)
                if out.tell() != length:
                    raise IOError("short capture transfer")

        if self.direct is not None:
            if displaced or self.direct.length is None:
                raise ValueError("incomplete direct mesh")
            if retain:
                streams = {"geometry.bin": self.direct}
                if instances and self.placements.tell():
                    streams["instances.bin"] = self.placements
                else:
                    self.placements.close()
                return streams
            # A catcher can read each input twice. Materialize in that case.
            try:
                with (self.folder / "geometry.bin").open("xb") as f:
                    self.direct.copy_to(f)
                if instances:
                    copy(self.placements, "instances.bin")
            finally:
                self.placements.close()
                self.direct.close()
            return
        try:
            if instances:
                copy(self.placements, "instances.bin")
            if retain:
                if displaced:
                    raise ValueError("expected displacement in memory")
                return self.source()
            if not displaced:
                copy(self.mesh, "geometry.bin")
        finally:
            if not retain:
                self.mesh.close()
            self.placements.close()


def publish_batch(out, indices, payload):
    """Tell the parent the batch is ready. One sequential mesh reader per layer."""
    import json
    import shutil
    streams = payload if isinstance(payload, dict) else ({"geometry.bin": payload} if payload is not None else {})
    # Readers open geometry first, then the placements table. Each gets
    # a separate FIFO, so a later reader cannot steal a previous frame.
    paths = [(out / str(i) / key, data) for i in indices for key, data in streams.items()]
    try:
        for path, _ in paths:
            os.mkfifo(path, 0o600)
        print("NB_LAYER_BATCH " + json.dumps(indices), flush=True)
        for path, stream in paths:
            with path.open("wb") as writer:
                if isinstance(stream, DirectMesh):
                    stream.copy_to(writer)
                else:
                    stream.seek(0)
                    shutil.copyfileobj(stream, writer, 1 << 20)
    finally:
        for stream in streams.values():
            stream.close()
