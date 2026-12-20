"""Cycles 3D and 4D Noise Texture Factor for evaluated mesh displacement."""

import itertools

import numpy as np


def _rot(x, bits):
    return (x << bits) | (x >> (32 - bits))


def _hash(x, y, z, w=None):
    # Same unsigned wrap and lane order as hash_uint3 / cell_hash4 in metal_pt.
    base = np.uint32(0xDEADBEEF + (12 if w is None else 16) + 13)
    a, b, c = base + x, base + y, base + z
    if w is not None:
        for rotation in (4, 6, 8, 16, 19, 4):
            a, b, c = b, c + b, (a - c) ^ _rot(c, rotation)
        a += w
    for rotation in (14, 11, 25, 16, 4, 14, 24):
        a, b, c = b, (c ^ b) - _rot(b, rotation), a
    return b


def _gradient(h, x, y, z, w=None):
    if w is not None:
        h = h & 31
        a = np.where(h < 24, x, y)
        b = np.where(h < 16, y, z)
        c = np.where(h < 8, z, w)
    else:
        h = h & 15
        a = np.where(h < 8, x, y)
        b = np.where(h < 4, y, np.where((h == 12) | (h == 14), x, z))
    value = np.where(h & 1, -a, a) + np.where(h & 2, -b, b)
    return value if w is None else value + np.where(h & 4, -c, c)


def _perlin(points):
    p = np.fmod(points, 100000.0) + np.float32(0.5) * (np.abs(points) >= 1000000)
    cell = np.floor(p)
    frac = p - cell
    cell = cell.astype(np.int32).view(np.uint32)
    fade = frac**3 * (frac * (frac * 6 - 15) + 10)
    total = np.zeros(p.shape[1], dtype=np.float32)
    for corner in itertools.product((0, 1), repeat=len(p)):
        h = _hash(*(v + bit for v, bit in zip(cell, corner)))
        value = _gradient(h, *(v - bit for v, bit in zip(frac, corner)))
        for weight, bit in zip(fade, corner):
            value *= weight if bit else 1 - weight
        total += value
    return total * (0.8344 if len(p) == 4 else 0.982)


def fbm(points, detail, roughness, lacunarity, normalize):
    """Evaluate in bounded batches. Share work between identical input coordinates."""
    detail = np.clip(detail, 0, 15)
    roughness = np.float32(np.clip(roughness, 0, 1))
    lacunarity = np.float32(lacunarity)
    values = np.empty((len(points), 1), dtype=np.float32)
    for start in range(0, len(points), 131072):
        block = np.ascontiguousarray(points[start : start + 131072], dtype=np.float32)
        # No sharing across UV seams or time values that differ by even one bit.
        rows = block.view(np.dtype((np.void, block.strides[0]))).ravel()
        _, indices, inverse = np.unique(rows, return_index=True, return_inverse=True)
        coords = block[indices].T.copy()
        total = np.zeros(len(indices), dtype=np.float32)
        previous = total
        weight = np.float32(0)
        amplitude = frequency = np.float32(1)
        for octave in range(int(np.ceil(detail)) + 1):
            total += amplitude * _perlin(coords * frequency)
            weight += amplitude
            value = (0.5 * total / weight + 0.5) if normalize else total
            if octave > detail:
                value = previous + (detail - int(detail)) * (value - previous)
            previous = value
            amplitude *= roughness
            frequency *= lacunarity
        values[start : start + len(block), 0] = value[inverse.ravel()]
    return values
