"""Find clusters of under-resolved highlights using only the current Cycles film.

A full render plus Cycles render regions, not a claim about stock OIDN.
"""

import numpy as np


def tiles(raw, clean, pitch=24):
    # Count large discrepancies with OIDN. A high value *alone* is not a reason to resample
    # a well-converged emitter, and isolated impulses in dark fog have no spatial support.
    h, w = raw.shape[:2]
    r = raw.max(-1)
    c = clean.max(-1)
    mask = (r > np.maximum(3.0, 8 * c)) & (c > 0.12)
    hit = np.pad(mask, ((0, -h % pitch), (0, -w % pitch)))
    return hit.reshape(hit.shape[0] // pitch, pitch, hit.shape[1] // pitch, pitch).sum((1, 3))


def boxes(raw, clean, pitch=24, limit=2):
    h, w = raw.shape[:2]
    density = tiles(raw, clean, pitch)
    active = set(zip(*np.nonzero(density >= 1)))
    areas = []
    while active:
        seed = min(active)
        active.remove(seed)
        blob = [seed]
        for y, x in blob:
            for v in range(y - 2, y + 3):
                for u in range(x - 2, x + 3):
                    if (v, u) in active:
                        blob.append((v, u))
                        active.remove((v, u))
        count = sum(int(density[y, x]) for y, x in blob)
        if count < 4 or len(blob) < 2:
            continue
        a, b = np.min(blob, axis=0) * pitch
        c, d = (np.max(blob, axis=0) + 1) * pitch
        if (d - b) * (c - a) > h * w * 0.045:
            continue
        pad = pitch
        box = tuple(map(int, (max(b - pad, 0), max(a - pad, 0), min(d + pad, w), min(c + pad, h))))
        area = (box[2] - box[0]) * (box[3] - box[1])
        areas.append((count / area**0.5, box))
    return [b for _, b in sorted(areas, reverse=True)[:limit]]


def extend(clean, patch, rect):
    # Fade over the outer 12px within the margin. The impulse itself and
    # the dark gaps around it both come from the new, independent Cycles render.
    x, y, u, v = rect
    h, w = patch.shape[:2]
    assert (h, w) == (v - y, u - x)
    x0 = np.minimum(np.arange(1, w + 1), np.arange(w, 0, -1))
    y0 = np.minimum(np.arange(1, h + 1), np.arange(h, 0, -1))
    fade = np.minimum(1.0, np.minimum(x0[None, :], y0[:, None]) / 12).astype("f")
    dst = clean[y:v, x:u]
    dst += (patch - dst) * fade[..., None]


def highlight_band(patch):
    """Keep the valleys as well as the peaks. Stay with OIDN outside the highlight."""
    p = patch.max(-1)
    a = np.pad(p, 2, mode="edge")
    m = np.maximum.reduce([a[2:-2, j : j + p.shape[1]] for j in range(5)])
    b = np.pad(m, ((2, 2), (0, 0)), mode="edge")
    t = (np.maximum.reduce([b[j : j + p.shape[0]] for j in range(5)]) - 0.85) / 0.6
    t = t.clip(0, 1)
    return (t * t * (3 - 2 * t))[..., None]
