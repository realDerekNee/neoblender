"""The light on small islands of the atlas, without its noise (tests: python3 test_near_light.py).

The denoiser reads the page as a picture, and an island a few texels wide gives it nothing to go by: Italian Flat's
cushions, unwrapped into 8,600 pieces, kept the speckles its floor lost. Next to each other in the scene the same texels
make one smooth surface, so each takes the mean of those around it that face the same way.
"""
import numpy as np

SMALL = 24  # texels: an island narrower than this, or with less than its square times two, is left to `smooth`


def small_islands(label, uv, face, area, size):
    """Per face, the world size of a texel if its island is small, else 0. `uv` (per corner, 0..1) and `face` (the
    corner's face), `label`: a face's island, `area`: a face's in the world, `size`: the page's in texels."""
    n = len(label)
    uv = np.asarray(uv, np.float64) * size
    lo, hi = np.full((n, 2), np.inf), np.full((n, 2), -np.inf)
    np.minimum.at(lo, label[face], uv)
    np.maximum.at(hi, label[face], uv)
    nxt = np.r_[np.arange(1, len(face)), 0]
    first = np.r_[True, np.diff(face) != 0]
    start = np.flatnonzero(first)
    last = np.r_[start[1:], len(face)] - 1
    nxt[last] = start
    twice = np.bincount(face, uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1], n)
    flat, world = np.bincount(label, np.abs(twice) / 2, n), np.bincount(label, area, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        texel = np.sqrt(world / np.maximum(flat, 1e-9))
    small = ((hi - lo).min(axis=1) < SMALL) | (flat < 2 * SMALL**2)
    return np.where(small & (flat > 0), texel, 0)[label].astype(np.float32)


def smooth(light, place, normal, texel, across=6, seed=1):
    """`light` (h, w, 3) with every texel where `texel` (its size in the world) isn't 0 replaced by the mean of those
    within about `across` texels of its `place` with its `normal`. What outshines them many times is noise, and is cut."""
    out, at = np.array(light, np.float32), np.flatnonzero(np.asarray(texel).ravel() > 0)
    if not len(at):
        return out
    raw, p, n = (np.asarray(x, np.float64).reshape(-1, 3)[at] for x in (light, place, normal))
    level = np.round(np.log2(np.asarray(texel, np.float64).ravel()[at] * across)).astype(int)
    rng = np.random.default_rng(seed)

    def mean(values, rounds):
        total, count = np.zeros_like(values), np.zeros(len(values))
        turns = [(np.linalg.qr(rng.normal(size=(3, 3)))[0], rng.random(3)) for _ in range(rounds)]
        for lv in np.unique(level):
            here = np.flatnonzero(level == lv)
            by = np.flatnonzero(np.abs(level - lv) <= 1)
            mine = level[by] == lv
            for turn, shift in turns:
                cell = np.floor(p[by] @ turn / 2.0**lv + shift).astype(np.int64)
                m = n[by] @ turn
                axis = np.abs(m).argmax(axis=1)
                side = axis * 2 + (m[np.arange(len(m)), axis] > 0)
                with np.errstate(over="ignore"):
                    key = (cell * np.array([73856093, 19349663, 83492791]) * 1000003).sum(axis=1) * 8 + side
                group = np.unique(key, return_inverse=True)[1].ravel()
                many = np.bincount(group)
                got = group[mine]
                count[here] += many[got]
                for c in range(3):
                    total[here, c] += np.bincount(group, values[by, c])[got]
        return total / count[:, None]

    # The usual light here, from fourth roots, which one texel in thousands lit by a stray path hardly moves.
    top = 6 * (mean(np.maximum(raw, 0) ** 0.25, 3) ** 4).max(axis=1) + 1e-6
    cut = raw * np.minimum(1, top / np.maximum(raw.max(axis=1), 1e-9))[:, None]
    out.reshape(-1, 3)[at] = mean(cut, 8)
    return out
