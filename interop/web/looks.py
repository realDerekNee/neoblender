"""How shiny a baked material is, in the numbers glTF has for it (used by blend_to_web.py).

Tests: python3 interop/web/test_looks.py (needs numpy)."""
import numpy as np


def head_on_tint(level, tint=(1.0, 1.0, 1.0)):
    """Blender's Specular IOR Level as a Specular Tint, or None when it changes nothing.

    The level (0.5 = as the IOR says) scales what a surface mirrors head on and leaves its edges, which mirror nearly
    everything at any level. glTF's specularColorFactor does the same; specularFactor, which Blender's exporter writes
    for a level below 0.5, dims the edges as well.
    """
    f0 = tuple(max(0.0, 2.0 * float(level) * float(c)) for c in tint)
    return None if all(abs(c - 1.0) < 0.02 for c in f0) else f0


def material_means(values, ids, id_names, wanted, keys):
    """{material: {key: mean}} of a baked picture's channels (`keys`, in order) over each material's own texels.

    `ids` holds the material's number (1, 2, ... in the order of `id_names`) per texel; `wanted` the keys to give for
    each material. A material with no texel of its own is left out.
    """
    ids = np.rint(ids)
    out = {}
    for n, name in enumerate(id_names, 1):
        if name not in wanted:
            continue
        own = values[ids == n]
        if len(own):
            mean = own.mean(0)
            out[name] = {k: float(mean[keys.index(k)]) for k in wanted[name]}
    return out
