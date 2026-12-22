"""Two checks on what Cycles baked, as plain array work (tests: python3 test_bake_checks.py).

- `emitting_ids`: which materials a page's emission map lights.
- `Passes`: sums a lightmap's passes and names the ones that lost part of their work on the GPU.
"""
import numpy as np


def emitting_ids(ids, lit):
    """The material numbers (1, 2, ...) with a lit texel, from a bake of each texel's material number (0: no island).

    A texel on the line between two materials can hold a bit of the neighbour's light, so only texels whose four
    neighbours are the same material count; a material with none of those (thin parts) counts with all it has.
    None when the numbers themselves are off (more than a few aren't whole: something cut or mixed them)."""
    n = np.rint(ids).astype(np.int32)
    if (np.abs(ids - n) >= 1e-3).sum() > 0.01 * (ids > 0).sum():
        return None
    same = np.ones(n.shape, bool)
    for axis in (0, 1):
        for step in (1, -1):
            same &= np.roll(n, step, axis) == n
    whole = np.abs(ids - n) < 1e-3
    solid = whole & same & (n > 0)
    thin = whole & (n > 0) & ~np.isin(n, np.unique(n[solid]))
    return {int(i) for i in np.unique(n[(solid | thin) & lit])}


def material_means(values, ids):
    """{material number: its mean value}, from a bake of `values` and one of the material numbers."""
    n = np.rint(ids).astype(np.int64)
    own = (np.abs(ids - n) < 1e-3) & (n > 0)
    count, total = np.bincount(n[own]), np.bincount(n[own], values[own].astype(np.float64))
    return {int(i): float(total[i] / count[i]) for i in np.flatnonzero(count)}


def blocks(img):
    """A page's mean light in 32 x 32 blocks."""
    h, w = (s // 32 for s in img.shape[:2])
    return img[:h * 32, :w * 32].max(axis=2).reshape(32, h, 32, w).mean(axis=(1, 3))


def missing(got, ref):
    """How much of the reference's light a pass lacks: dark patches, or a little less nearly everywhere.

    Block by block, more light makes up for less, so noise cancels out; a block counts for at most twice its light, so
    a few fireflies can't hide a loss."""
    total = max(1e-12, float(ref.sum()))
    low = got < 0.5 * ref
    return max(float((ref - got)[low].sum()), float((ref - np.minimum(got, 2 * ref)).sum())) / total


def added(got, ref):
    """Whether a pass has light the reference lacks: all over (more than 5%), or in many blocks. A few fireflies aren't."""
    bright = got > 1.5 * ref + 0.05 * float(ref.mean())
    return float(got.sum()) > 1.05 * float(ref.sum()) or bright.sum() > 0.03 * (ref > 0).sum()


class Passes:
    """The sum of a lightmap's passes: the same light every time, with other noise.

    Metal drops the command buffers of a process when another one's crash resets the GPU. A pass that lost them all
    comes back black; one that lost some is darker, in patches or all over, and nothing says so (Under the Ice: one of
    six passes lacked 8% of its light, in another run 9%). A pass with under 99% of the light of the first three's
    median is baked again. So is one with light of its own: one of Italian Flat's 22 came back with the lower left of the
    page lifted by an even grey, and nothing in the log. It left a straight edge across the floor."""

    def __init__(self):
        self.total, self.held, self.ref = None, [], None

    def _add(self, part):
        self.total = part if self.total is None else self.total + part

    def add(self, key, part, was=None, trust=False):
        """Take a pass; returns [(key, its blocks)] for the passes to bake again with the same seed.

        `was`: what this pass gave the first time. The same again is its own noise, not damage. `trust`: no check."""
        got = blocks(part)
        if trust or was is not None and np.allclose(got, was, rtol=0.02, atol=1e-6):
            self._add(part)
            return []
        if self.ref is None:
            self.held.append((key, part, got))
            if len(self.held) < 3:
                return []
            self.ref = np.median([g for _, _, g in self.held], axis=0)
            taken, self.held = self.held, []
        else:
            taken = [(key, part, got)]
        again = []
        for k, p, g in taken:
            if missing(g, self.ref) > 0.01 or added(g, self.ref):
                again.append((k, g))
            else:
                self._add(p)
        return again

    def finish(self):
        """The sum; with fewer than three passes there was nothing to compare."""
        for _, p, _ in self.held:
            self._add(p)
        self.held = []
        return self.total
