"""Anonymous POSIX film owned for exactly one paired render and composition."""

import json
import mmap
import os
import secrets
from contextlib import contextmanager


def stride(width, height, pixel_bytes=48):
    if pixel_bytes not in (12, 48, 64):
        raise ValueError("invalid film stride")
    size = width * height * pixel_bytes
    if min(width, height) <= 0:
        raise ValueError("invalid film dimensions")
    p = mmap.PAGESIZE
    return (size + p - 1) // p * p


def size(width, height, count, pixel_bytes=48):
    frame = stride(width, height, pixel_bytes)
    total = frame * count
    if not 1 <= count <= 25 or total > 3 << 30 or frame > 1 << 30:
        raise ValueError("shared film exceeds budget")
    return total


@contextmanager
def allocate(snapshot, count, meta=None, *, clean=False):
    import _posixshmem

    if meta is None:
        meta = json.loads((snapshot / "native.json").read_text())
    if meta.get("border"):
        raise ValueError("shared handoff requires full frames")
    pixel_bytes = 12 if clean else (64 if meta.get("camera_passes") else 48)
    length = size(meta["width"], meta["height"], count, pixel_bytes)
    # No path or long-lived name. Only these two children get a descriptor.
    name = "/nb" + secrets.token_hex(12)
    fd = _posixshmem.shm_open(name, os.O_CREAT | os.O_EXCL | os.O_RDWR, mode=0o600)
    try:
        _posixshmem.shm_unlink(name)
        os.ftruncate(fd, length)
        if fd < 3 or os.fstat(fd).st_size != length:
            raise ValueError("incomplete shared allocation")
        yield fd
    finally:
        os.close(fd)


def reader(fd, width, height, count, index, pixel_bytes=48):
    if fd < 3 or not 0 <= index < count:
        raise ValueError("invalid frame")
    if os.fstat(fd).st_size != size(width, height, count, pixel_bytes):
        raise ValueError("shared film size mismatch")
    return mmap.mmap(
        fd,
        width * height * pixel_bytes,
        access=mmap.ACCESS_READ,
        offset=index * stride(width, height, pixel_bytes),
    )
