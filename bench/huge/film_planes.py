"""Read the renderer's interleaved linear film into Blender-ready RGBA buffers."""

import ctypes as ct
import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def _accelerated():
    path = Path(__file__).resolve().parents[2] / "target/release/libnbplanes.dylib"
    if not path.is_file():
        return None
    library = ct.CDLL(str(path))
    fn = getattr(library, "nb_unpack_planes", None)
    if fn is None:  # Previous optional dylib. Never call it with the new ABI.
        return None
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_size_t, ct.c_float, ct.c_size_t] + [ct.c_void_p] * 8
    fn.restype = ct.c_int
    return fn


_native = _accelerated()


def open_film(path, width, height):
    with Path(path).open("rb") as stream:
        if stream.seek(0, 2) not in (width * height * 48, width * height * 64) or min(width, height) < 1:
            raise ValueError("invalid native film size")
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


def unpack(source, width, height, samples, channels):
    """Flip in place in the destination coordinate system. No bpy calls here."""
    channels = set(channels)
    if not np.isfinite(samples) or samples < 1 or not channels or not channels <= set(range(8)):
        raise ValueError("invalid native film configuration")
    if min(width, height) < 1:
        raise ValueError("invalid film dimensions")
    stride, remainder = divmod(memoryview(source).nbytes, width * height * 16)
    if remainder or stride not in (3, 4) or (stride == 3 and channels & {3, 4, 5}):
        raise ValueError("missing camera planes or invalid film stride")
    raw = np.ndarray((height, width, stride, 4), dtype="<f4", buffer=source)
    planes = {i: np.empty((height, width, 4), np.float32) for i in channels}
    scale = np.float32(samples)
    if (
        _native
        and raw.ctypes.data % 16 == 0
        and all(a.ctypes.data % 16 == 0 for a in planes.values())
    ):
        pointers = [planes[i].ctypes.data if i in planes else None for i in range(8)]
        status = _native(raw.ctypes.data, width, height, scale, stride, *pointers)
        if status < 0:
            raise ValueError("nonfinite native passes")
        if not status:
            raise ValueError("empty native passes")
        return planes

    def chunk(part):
        y0, y1 = part
        # Validate every pass, even when the graph reads only Combined.
        rows = raw[y0:y1]
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite native passes")
        for j, plane in planes.items():
            dst = plane[height - y1 : height - y0]
            src = rows[::-1]
            if j in (4, 5, 7):
                idx = {4: 3, 5: 1, 7: 0}[j]
                np.divide(src[:, :, idx, 3:4], 1 if j == 5 else scale, out=dst[:, :, :3])
                dst[:, :, 3] = 1
            else:
                # The instance tracer writes undenoised, premultiplied sums.
                # Noisy Image owns its raw buffer even when Image is identical.
                np.divide(src[:, :, 0 if j == 6 else j], scale, out=dst)
                if stride == 4 and j in (1, 3):
                    dst[:, :, 3] = 1
        return rows[:, :, 0, :3].max()

    block = max(1, (height + 7) // 8)
    spans = [(i, min(height, i + block)) for i in range(0, height, block)]
    with ThreadPoolExecutor(max_workers=4) as threads:
        if max(threads.map(chunk, spans)) <= 0:
            raise ValueError("empty native passes")
    return planes
