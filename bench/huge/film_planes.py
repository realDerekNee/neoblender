"""Read the renderer's interleaved linear film into Blender-ready RGBA buffers."""

import mmap
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


def open_film(path, width, height):
    with Path(path).open("rb") as stream:
        if stream.seek(0, 2) != width * height * 48 or min(width, height) < 1:
            raise ValueError("invalid native film size")
        return mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)


def unpack(source, width, height, samples, channels):
    """Flip in place in the destination coordinate system. No bpy calls here."""
    if samples < 1 or set(channels) not in ({0}, {0, 1, 2}):
        raise ValueError("invalid native film configuration")
    raw = np.ndarray((height, width, 3, 4), dtype="<f4", buffer=source)
    planes = {i: np.empty((height, width, 4), np.float32) for i in channels}
    scale = np.float32(samples)

    def chunk(part):
        y0, y1 = part
        # All three passes must be finite even if the graph reads only Combined.
        rows = raw[y0:y1]
        if not np.isfinite(rows).all():
            raise ValueError("nonfinite native passes")
        for j, plane in planes.items():
            np.divide(rows[::-1, :, j], scale, out=plane[height - y1 : height - y0])
        return planes[0][height - y1 : height - y0, :, :3].max()

    stride = max(1, (height + 7) // 8)
    spans = [(i, min(height, i + stride)) for i in range(0, height, stride)]
    with ThreadPoolExecutor(max_workers=4) as threads:
        if max(threads.map(chunk, spans)) <= 0:
            raise ValueError("empty native passes")
    return planes
