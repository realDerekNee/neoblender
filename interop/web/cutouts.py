"""Which faces of a see-through material need to be drawn as such (tests: python3 test_cutouts.py, numpy only).

A baked material with any transparency in its nodes went out blended, and a browser draws blended faces without
writing depth: in Gaku, whose 35 materials all can fade, the church, the roof tiles and the chairs were painted over by
what stands behind them. Most of such faces are solid, and what isn't is mostly a cut-out.
"""
import numpy as np

SOLID, CLEAR = 0.96, 0.02


def alpha_range(alpha, uv):
    """The least and the most opacity on each triangle. `alpha` (h, w), row 0 at v = 0; `uv` (n, 3, 2)."""
    h, w = alpha.shape
    p = np.asarray(uv, np.float64) * (w, h)
    lo, hi = np.ones(len(p), np.float32), np.zeros(len(p), np.float32)
    side = np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2).max(axis=1)
    steps = 2 ** np.ceil(np.log2(np.clip(side, 4, max(h, w)))).astype(int)  # a sample a texel
    for k in np.unique(steps):
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        i, j = i[i + j <= k], j[i + j <= k]
        bary = np.stack([k - i - j, i, j], 1) / k * (1 - 1 / k) + 1 / (3 * k)  # off the very edge, others' texels
        own = np.flatnonzero(steps == k)
        for part in np.array_split(own, max(1, int(len(own) * len(bary) / 4e6))):
            q = np.einsum("bk,nkc->nbc", bary, p[part]).astype(int)
            a = alpha[np.clip(q[..., 1], 0, h - 1), np.clip(q[..., 0], 0, w - 1)]
            lo[part], hi[part] = a.min(axis=1), a.max(axis=1)
    return lo, hi


def drawn_as(alpha, uv, faces=None, count=None):
    """Per face, whether it is solid, and how the rest of the material is to be drawn: "MASK" for cut-outs, whose
    opacity goes from nothing to all within a texel or two, "BLEND" for what is really half there, None when all is
    solid. `faces` says which of `count` faces each triangle is of. Also the mean opacity of what isn't solid."""
    faces = np.arange(len(uv)) if faces is None else np.asarray(faces)
    lo, hi = alpha_range(alpha, uv)
    least = np.ones(faces.max(initial=-1) + 1 if count is None else count)
    np.minimum.at(least, faces, lo)
    solid = least >= SOLID
    rest = np.flatnonzero(~solid[faces])
    if not len(rest):
        return solid, None, 1.0
    h, w = alpha.shape
    t = np.asarray(uv, np.float64)[rest]
    e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]) + 1e-12
    rng = np.random.default_rng(1)
    k = rng.choice(len(t), 100000, p=area / area.sum())
    r = rng.random((len(k), 2))
    r[r.sum(axis=1) > 1] = 1 - r[r.sum(axis=1) > 1]
    q = ((t[k, 0] + e[k] * r[:, :1] + f[k] * r[:, 1:]) * (w, h)).astype(int)
    x, y = np.clip(q[:, 0], 1, w - 2), np.clip(q[:, 1], 1, h - 2)
    a = alpha[y, x]
    near = np.stack([alpha[y + dy, x + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    half = (a > 0.1) & (a < 0.9)
    crisp = half.mean() < 0.02 or np.median(np.ptp(near, axis=0)[half]) > 0.4
    return solid, "MASK" if crisp and (a < 0.5).any() and (a > 0.5).any() else "BLEND", float(a.mean())
