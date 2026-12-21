"""Static Hosek-Wilkie XYZ model parameters, evaluated on directions by Metal."""
import math

import numpy as np


def coefficients(sun, turbidity, albedo):
    from hosek_xyz import XYZ

    direction = np.asarray(sun, dtype=float)
    if direction.shape != (3,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1.e-9:
        raise ValueError("invalid sky direction")
    if not math.isfinite(turbidity) or not math.isfinite(albedo):
        raise ValueError("invalid sky parameters")
    direction /= np.linalg.norm(direction)
    elevation = math.asin(min(max(0.0, direction[2]), 1.0))
    x = (elevation / (math.pi * .5)) ** (1.0 / 3.0)
    bezier = np.array([math.comb(5, i) * x**i * (1 - x)**(5-i) for i in range(6)])
    # Rows are XYZ, surface albedo, turbidity, elevation control point, coefficient.
    data = np.asarray(XYZ).reshape(3, 2, 10, 6, 10)
    t = min(max(float(turbidity), 1.0), 10.0) - 1
    index = min(int(t), 8)
    u = t - index
    a = min(max(float(albedo), 0.0), 1.0)
    sky = data[:, 0] * (1 - a) + data[:, 1] * a
    band = sky[:, index] * (1 - u) + sky[:, index + 1] * u
    params = np.einsum("k,ckj->jc", bezier, band)
    return [[*direction.tolist(), 0.0], *[[*row, 0.0] for row in params.tolist()]]
