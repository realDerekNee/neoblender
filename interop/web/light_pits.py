"""Pitch-black specks in a baked lightmap.

A point of a lit scene gets some light, if only by way of other surfaces. Where two layers all but touch (a fold of a
blanket, a sleeve on an arm) the bake's rays start inside the other layer and the texel comes out as nothing at all: the
blanket of Monster Under the Bed had a row of black dots along one fold, on the side the camera sees. Such texels take
the light beside them. Only those near lit ones: what lies deep inside something else keeps its black, unseen.

Not for a lightmap of direct light alone, whose shadows are black by right.
"""
import numpy as np

REACH = 6  # texels
DARK = 2e-3  # of the lit texels' median


def grow(mask, steps=1):
    for _ in range(steps):
        out = mask.copy()
        out[1:] |= mask[:-1]
        out[:-1] |= mask[1:]
        out[:, 1:] |= mask[:, :-1]
        out[:, :-1] |= mask[:, 1:]
        mask = out
    return mask


def pits(light, covered, reach=REACH):
    """Which covered texels to fill like the gaps between islands: no light in them, lit ones near them. A speck's rim
    goes with it, half black already."""
    level = light.max(axis=2)
    lit = covered & (level > 0)
    if not lit.any():
        return np.zeros_like(covered)
    black = covered & (level <= DARK * float(np.median(level[lit])))
    if not black.any():
        return black
    # An island's own edge isn't a rim: only texels that touch a black one of the light sheet itself.
    rim = grow(black) & covered & ~black
    good = covered & ~black & ~rim
    return (black | rim) & grow(good, reach)
