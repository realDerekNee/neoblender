"""Bounded read-only copy of evaluated path keys on the audited Blender build.

Use only during RenderEngine.render, on Blender's main thread. This is an
optional ABI adapter for legacy hair, never an on-disk cache. All unfamiliar
builds or storage layouts use the public co_hair path. No borrowed buffer
escapes the call or goes to a worker.
"""

import ctypes
import sys

import numpy as np

BUILD = b"02f0899d78e3"
KEY_BYTES = 60
BLOCK = 1024


def layout(ps, first, n, step, build):
    # Verified against the running build's ParticleSystem DNA. Runtime
    # ParticleCacheKey is 3 floats of co, 11 floats of attributes and
    # a signed segment count in the first key. Only use evaluated children.
    if (
        sys.platform != "darwin"
        or build != BUILD
        or ctypes.sizeof(ctypes.c_void_p) != 8
        or not first
        or n < 64
        or step < 2
        or n * step > 44000000
    ):
        return None
    base = ps.as_pointer()
    if not base:
        return None
    ptr = ctypes.c_void_p.from_address
    if (
        ptr(base + 16).value != ps.settings.as_pointer()
        or ptr(base + 24).value != ps.particles[0].as_pointer()
        or ptr(base + 32).value != ps.child_particles[0].as_pointer()
        or ctypes.c_int.from_address(base + 320).value != first
        or ctypes.c_int.from_address(base + 328).value != n
        or ctypes.c_int.from_address(base + 336).value != n
    ):
        return None
    address = ptr(base + 64).value
    if not address or address % 8:
        return None
    table = np.ctypeslib.as_array((ctypes.c_uint64 * n).from_address(address))
    if not table.all() or np.any(table & 3):
        return None
    # Blender allocates blocks independently. Never assume two adjacent
    # blocks share an allocation, even when their addresses are consecutive.
    stride = step * KEY_BYTES
    changes = np.diff(table)
    changes[BLOCK - 1 :: BLOCK] = stride
    if not np.all(changes == stride):
        return None
    return table[::BLOCK].copy()


def copy_paths(blocks, begin, count, step):
    out = np.empty((count, step, 3), np.float32)
    done = 0
    while done < count:
        page, index = divmod(begin + done, BLOCK)
        take = min(count - done, BLOCK - index)
        address = int(blocks[page]) + index * step * KEY_BYTES
        keys = np.ctypeslib.as_array(
            (ctypes.c_float * (take * step * 15)).from_address(address)
        ).reshape(take, step, 15)
        end = keys[:, 0, 14].view(np.int32)
        if end.min() < -1 or end.max() >= step:
            raise ValueError("unrecognized path lengths")
        buf = out[done : done + take]
        buf[:] = keys[:, :, :3]
        if end.min() < step - 1:
            buf[np.arange(step, dtype=np.int32) > end[:, None]] = 0
        done += take
    return out


def checked_paths(ps, obj, first, count, step, build):
    pages = layout(ps, first, count, step, build)
    if pages is None:
        return None
    try:
        for i in sorted({0, count // 2, count - 1, min(count - 1, BLOCK)}):
            data = copy_paths(pages, i, 1, step)[0]
            for j in sorted({0, 1, step // 2, step - 1}):
                oracle = ps.co_hair(object=obj, particle_no=first + i, step=j)
                # RNA may multiply by an inverse transform and back. Reject
                # actual coordinate changes and mismatched sentinel zeros.
                if bool(data[j].any()) != any(oracle) or not np.allclose(
                    data[j], oracle, rtol=5.0e-7, atol=6.0e-7
                ):
                    return None
    except ValueError:
        return None
    return pages


def pack_paths(coords, root, profile):
    """Never touch RNA in workers. Keep all strands in emitter order."""
    ni, step, _ = coords.shape
    radius_scale, tip, base, shape, world_scale, close = profile
    length = np.zeros((ni, step), np.float32)
    # Legacy co_hair returns zero past the tip. Do not create a segment
    # from the last real key to the world origin.
    real = np.any(coords != 0.0, axis=2)
    ends = np.max(np.where(real, np.arange(step), 0), axis=1)
    if np.any(ends < step - 1):
        coords = np.take_along_axis(
            coords, np.minimum(np.arange(step), ends[:, None])[:, :, None], 1
        )
    length[:, 1:] = np.linalg.norm(np.diff(coords, axis=1), axis=2).cumsum(axis=1)
    good = length[:, -1] > 1.0e-8
    root[:, 2] = length[:, -1]
    norm = length / np.maximum(length[:, -1:], 1.0e-12)
    exponent = 1.0 + shape if shape < 0 else 1.0 / max(1.0 - shape, 1.0e-6)
    radius = (
        0.5
        * radius_scale
        * (tip + (base - tip) * np.maximum(1.0 - norm, 0) ** exponent)
    )
    radius *= world_scale
    if close:
        radius[norm >= 1.0] = 0
    radius[~good] = 0.0
    knots = np.empty((ni, step + 2, 4), "<f4")
    knots[:, 1:-1, :3] = coords
    knots[:, 1:-1, 3] = radius
    knots[:, 0] = knots[:, 1]
    knots[:, -1] = knots[:, -2]
    return root, knots, np.pad(norm, ((0, 0), (1, 1)), mode="edge"), int((~good).sum())


class StrandWriter:
    """Bound in-flight storage, drain in order before closing the export."""

    def __init__(self, roots, points, intercept, stats):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        self.files = roots, points, intercept
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.stats = stats
        self.pending = deque()

    def drain(self):
        a, b, c, lost = self.pending.popleft().result()
        self.stats["degenerate"] += lost
        for array, stream in zip((a, b, c), self.files, strict=True):
            array.tofile(stream)

    def append(self, coords, root, profile):
        if len(self.pending) >= 5:
            self.drain()
        self.pending.append(self.pool.submit(pack_paths, coords, root, profile))

    def __enter__(self):
        return self

    def finish(self):
        while self.pending:
            self.drain()

    def __exit__(self, *exc):
        self.pool.shutdown(wait=True, cancel_futures=True)
