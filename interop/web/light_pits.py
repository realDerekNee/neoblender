"""Pitch-black specks in a baked lightmap.

A point of a lit scene gets some light, if only by way of other surfaces. Where two layers all but touch (a fold of a
blanket, a sleeve on an arm) the bake's rays start inside the other layer and the texel comes out as nothing at all: the
blanket of Monster Under the Bed had a row of black dots along one fold, on the side the camera sees. Such texels take
the light beside them.

Only specks: where something stands on a floor the floor under it is black too, and the dark edge around it is a shadow
that belongs there. In a scene of two thousand small parts (Cozy Kitchen) that ground is a strip a few texels wide, so
what counts is how much black there is around a texel, not whether it fills a square: with squares a tenth of that
lightmap was filled, contact shadows and all, and the counter came out in blotches. And not for a lightmap of direct
light alone, whose shadows are black by right.
"""
import numpy as np

DARK = 2e-3  # no light: this much of the lit texels' median
SIDE = 6  # texels each way that count as a texel's surroundings
FEW = 40  # more black texels than this among the 289 around one (NEAR each way): hidden ground, not a speck
NEAR = 8
DIM = 0.4  # around a speck: what has less than this much of its surroundings' light was half in the dark itself


def around(x, side):
    """Sums over the square of `side` texels each way around every texel."""
    k = 2 * side + 1
    p = np.pad(x.astype(np.float64), ((side + 1, side), (side + 1, side))).cumsum(axis=0).cumsum(axis=1)
    return p[k:, k:] - p[:-k, k:] - p[k:, :-k] + p[:-k, :-k]


def pits(light, covered):
    """Which covered texels to fill like the gaps between islands."""
    level = light.max(axis=2)
    lit = covered & (level > 0)
    if not lit.any():
        return np.zeros_like(covered)
    black = covered & (level <= DARK * float(np.median(level[lit])))
    if not black.any():
        return black
    ground = black & (around(black, NEAR) > FEW + 0.5)
    speck = black & ~(around(ground, 2) > 0.5)
    rim = covered & (around(speck, 1) > 0.5)
    near = covered & ~black & (around(speck, 4) > 0.5)
    good = covered & ~black & ~rim
    dim = np.zeros_like(covered)
    for _ in range(2):  # again once the dimmest are out of the average
        n = around(good & ~dim, SIDE)
        dim |= near & (level < DIM * around(np.where(good & ~dim, level, 0), SIDE) / np.maximum(n, 1))
    return speck | (rim & ~black) | dim
