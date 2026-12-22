"""Baked texels where a visitor sees them, as plain array work (tests: python3 test_density.py).

Texels shared out by area go where nobody looks: of Italian Flat's pages the walls of its other rooms had half a million,
the cushions in front of the camera five thousand, about one for each of their islands, and showed as speckles. In a set
that is shown from one side (an orbit limit), every island gets texels by the size its pixels have on screen instead:
one over the distance it is seen from, and little for what no viewpoint sees.
"""
import numpy as np

HIDDEN = 0.12  # for an object nobody sees; it still lights and mirrors
TURNED = 0.4   # for the sides out of view of an object that is seen


def uv_islands(vert, uv, face, faces):
    """A label per face; faces share one when they share a corner in the unwrap (same vertex, same place)."""
    q = np.round(np.asarray(uv, np.float64) * 2**22).astype(np.int64)
    corner = np.column_stack([np.asarray(vert, np.int64), q])
    order = np.lexsort(corner.T[::-1])
    new = np.r_[True, (np.diff(corner[order], axis=0) != 0).any(axis=1)] if len(order) else np.zeros(0, bool)
    key = np.empty(len(order), np.int64)
    key[order] = np.cumsum(new) - 1
    face, label = np.asarray(face), np.arange(faces)
    n = int(key.max()) + 1 if len(key) else 0
    while True:
        low = np.full(n, faces, np.int64)
        np.minimum.at(low, key, label[face])
        best = label.copy()
        np.minimum.at(best, face, low[key])
        while (best[best] != best).any():
            best = best[best]
        if (best == label).all():
            return label
        label = best


def grid(cam, forward, up, tan_half, aspect, w, h, spread=1.1):
    """Directions of `w` x `h` rays through a view a little wider than the frame (`tan_half`: half its height)."""
    f = np.asarray(forward, float) / np.linalg.norm(forward)
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    x = (np.arange(w) + 0.5) / w * 2 - 1
    y = 1 - (np.arange(h) + 0.5) / h * 2
    d = f + (np.tile(x, h)[:, None] * r * aspect + np.repeat(y, w)[:, None] * u) * tan_half * spread
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def face_weights(label, hit, away, seen):
    """What each face's island is scaled by: `hit`: the nearest distance a ray met each face at (inf: none did),
    `away`: each face's distance from the film's camera, `seen`: whether any viewpoint sees the object."""
    n = len(label)
    near, plain = np.full(n, np.inf), np.full(n, np.inf)
    order = np.lexsort((hit, label))
    lab, d = label[order], hit[order]
    ok = np.isfinite(d)
    first = np.flatnonzero(np.r_[True, np.diff(lab) != 0]) if n else np.zeros(0, int)
    count = np.add.reduceat(ok, first) if n else first
    # a quarter of the way into its hits: one near corner doesn't decide for a whole floor
    pick = first + np.maximum(count - 1, 0) // 4
    near[lab[first]] = np.where(count > 0, d[pick], np.inf)
    np.minimum.at(plain, label, away)
    w = np.where(np.isfinite(near), 1 / near, (TURNED if seen else HIDDEN) / plain)
    return w[label]
