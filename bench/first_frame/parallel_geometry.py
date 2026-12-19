"""Bounded, ordered conversion of owned arrays. No worker touches Blender RNA."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import os
import time

import numpy as np


def corners(record, matrix):
    local, ids, normals, tex, ix = record[:5]
    rot = matrix[:3, :3]
    pos = local @ rot.T + matrix[:3, 3]
    v = np.empty((len(ids), 8), np.float32)
    v[:, :3] = np.take(pos, ids, axis=0)
    norm = normals @ np.linalg.inv(rot)
    v[:, 3:6] = norm / np.maximum(np.linalg.norm(norm, axis=-1, keepdims=True), 1.e-20)
    v[:, 6:] = tex if tex is not None else 0.
    if np.linalg.det(rot) < 0:
        ix = ix[:, ::-1]
    return np.take(v, ix, axis=0)


def pack(fd, offset, record, matrix):
    a = corners(record, matrix)
    if not np.isfinite(a).all():
        raise ValueError("non-finite geometry")
    start = time.perf_counter()
    raw = memoryview(a.astype("<f4", copy=False)).cast("B")
    while raw:
        n = os.pwrite(fd, raw, offset)
        if n <= 0:
            raise OSError("short geometry write")
        raw = raw[n:]
        offset += n
    return (time.perf_counter() - start) * 1000


class ParallelGeometry:
    def __init__(self, stream, profile):
        self.stream, self.profile = stream, profile
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.pending = deque()
        profile["parallel_triangles"] = 0

    def __enter__(self):
        return self

    def submit(self, record, matrix):
        if len(self.pending) >= 4:
            self.profile["write_ms"] += self.pending.popleft().result()
        count = len(record[4])
        start = self.stream.tell()
        self.stream.seek(start + count * 96)
        self.pending.append(self.pool.submit(pack, self.stream.fileno(), start, record, matrix))
        self.profile["parallel_triangles"] += count

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True)
        for future in self.pending:
            self.profile["write_ms"] += future.result()
