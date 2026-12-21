"""Precompute the direction-independent part of a Hosek-Wilkie sky."""
import math
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _table():
    values = np.loadtxt(Path(__file__).with_name("hosek_xyz.csv"), delimiter=",")
    return values.reshape(3, 2, 10, 6, 10)


def sky_rows(node):
    """Eleven constant rows. The VM evaluates the actual linked vector per hit."""
    sun = np.array(node.sun_direction, dtype=float)
    sun[2] = max(sun[2], 0.0)
    length = np.linalg.norm(sun)
    if not length or not np.isfinite(length):
        raise ValueError("invalid sky direction")
    sun /= length
    elevation = math.asin(sun[2])
    x = (elevation * 2 / math.pi) ** (1 / 3)
    basis = [math.comb(5, j) * x**j * (1 - x)**(5 - j) for j in range(6)]
    t = np.clip(node.turbidity, 1.0, 10.0) - 1
    i = min(int(t), 8)
    a = node.ground_albedo
    xyz = np.einsum("catjk,a,t,j->kc", _table()[:, :, i:i + 2],
                    [1 - a, a], [1 - (t - i), t - i], basis)
    xyz[9] *= 2 * math.pi / 683.0
    if not np.isfinite(xyz).all():
        raise ValueError("nonfinite sky coefficients")
    return [(*row, 0.0) for row in [sun.tolist(), *xyz.tolist()]]
