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


def shorten(extent, area, fill=0.5, most=0.9):
    """What each island's size is scaled by so that a few long ones don't hold back the page: the packer makes room for
    the longest, and the Barcelona Pavilion's terrace left 91% of the page empty. `extent`: an island's longer side,
    `area`: its own, in the same units; the islands are to fill `fill` of the page, none longer than `most` of it."""
    extent, area = np.asarray(extent, np.float64), np.asarray(area, np.float64)
    f = np.ones(len(area))
    for _ in range(50):
        scale = np.sqrt(fill / max((area * f**2).sum(), 1e-30))
        new = np.minimum(1, most / np.maximum(extent * scale, 1e-30))
        if np.allclose(new, f, rtol=1e-4):
            break
        f = new
    return f


def split_pages(area, n):
    """Which of `n` pages each object goes on, by the texels it asks for: the largest first, each to the page with the
    least so far. Unless a few hold most of it: the Barcelona Pavilion's pool, terrace and water asked for six sevenths,
    and its walls and lilies had a dozen texels across. Such ones take the first page and the rest share the others."""
    area = np.asarray(area, np.float64)
    order = np.argsort(-area, kind="stable")
    page, load = np.zeros(len(area), int), np.zeros(n)
    few = max(1, len(area) // 20)
    share = np.cumsum(area[order]) / max(area.sum(), 1e-30)
    apart = int(np.searchsorted(share, 0.7) + 1) if n > 1 and len(area) > few and share[few - 1] >= 0.7 else 0
    if apart:
        load[0] = np.inf
    for i in order[apart:]:
        page[i] = k = int(load.argmin())
        load[k] += area[i]
    return page


def claimed_twice(tri, owner, size=2048):
    """The share of the used texels that triangles of two owners lie on. `tri` (n, 3, 2) in 0..1."""
    tri = np.asarray(tri, np.float64) * size
    e, f = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    real = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) > 1e-9
    tri, owner = tri[real], np.asarray(owner)[real]
    low = np.floor(tri.min(axis=1)).astype(int)
    extent = np.maximum(np.ceil(tri.max(axis=1)).astype(int) - low, 1).max(axis=1)
    most, least = np.full(size * size, -1, np.int64), np.full(size * size, 1 << 40, np.int64)
    side = 1
    while side < 2 * extent.max(initial=0):
        these = np.flatnonzero((extent <= side) & (extent > side // 2))
        step = np.arange(side) + 0.5
        for part in np.array_split(these, len(these) * side * side // 20_000_000 + 1):
            t = tri[part]
            x, y = low[part, 0, None, None] + step[None, None], low[part, 1, None, None] + step[None, :, None]
            turn = []
            for i in range(3):
                a, b = t[:, i, :, None, None], t[:, (i + 1) % 3, :, None, None]
                turn.append((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (b[:, 1] - a[:, 1]) * (x - a[:, 0]))
            k, dy, dx = np.nonzero((np.min(turn, axis=0) > 1e-6) | (np.max(turn, axis=0) < -1e-6))
            at = np.clip(low[part[k], 1] + dy, 0, size - 1) * size + np.clip(low[part[k], 0] + dx, 0, size - 1)
            np.maximum.at(most, at, owner[part[k]])
            np.minimum.at(least, at, owner[part[k]])
        side *= 2
    used = most >= 0
    return float((most != least)[used].sum() / max(1, used.sum()))
