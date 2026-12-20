"""Estimate material response from independent on/off seed pairs.

Each engine and variant uses the same ordered seeds and crop. Never form a
product between two responses at the same seed, even across engines. This
permits common random numbers without counting shared noise as signal.
"""

from math import sqrt

import numpy as np


def _responses(records):
    """Return a seed-by-pixel matrix and the mean reference image norm."""
    on, off = [np.asarray(frame, dtype=np.float64) for frame in records]
    if (
        on.shape != off.shape
        or on.ndim < 2
        or on.shape[0] < 2
        or not on.size
        or not np.isfinite(on).all()
        or not np.isfinite(off).all()
    ):
        raise ValueError("invalid on/off sample groups")
    return (on - off).reshape(len(on), -1), float(np.linalg.norm(on.mean(axis=0)))


def _estimate(x, y):
    def cross(a, b):
        # Sum i != j in linear storage. Images need not have zero mean.
        n = len(a)
        return float(np.sum(a.sum(0) * b.sum(0)) - np.sum(a * b)) / (n * (n - 1))

    energy = cross(y, y)
    delta = x - y
    error = cross(delta, delta)
    return {
        "gain": cross(x, y) / energy if energy > 0 else None,
        "signed_error": error,
        "signal": energy,
        "cross_pct": 100 * sqrt(error / energy) if energy > 0 and error >= 0 else None,
    }


def _se(values):
    if any(value is None for value in values):
        return None
    return float(np.std(values) * sqrt(len(values) - 1))


def measure(native, cycles, seeds, *, previous=None):
    """Use all unequal-seed pairs. Estimate uncertainty by leaving out whole seeds.

    With a previous version sampled on the same seeds, the gain change is
    paired within seed and measured against the same Cycles denominator.
    Standard errors are diagnostics, not hard bounds or acceptance tests.
    """
    x, _ = _responses(native)
    y, full = _responses(cycles)
    if (
        np.shape(native[0]) != np.shape(cycles[0])
        or len(seeds) != len(y)
        or len(set(seeds)) != len(y)
        or not full > 0
    ):
        raise ValueError("inconsistent seeds, crop or reference")
    variants = {"": x}
    if previous is not None:
        if np.shape(previous[0]) != np.shape(native[0]):
            raise ValueError("inconsistent comparison crop")
        old, _ = _responses(previous)
        variants["change_"] = x - old

    out = _estimate(x, y)
    error = out["signed_error"]
    out["rms_pct_of_image"] = 100 * sqrt(error) / full if error >= 0 else None
    for prefix, values in variants.items():
        if prefix:
            out["change_gain"] = _estimate(values, y)["gain"]
        if len(y) < 3:
            continue
        leave = [
            _estimate(np.delete(values, i, 0), np.delete(y, i, 0))
            for i in range(len(y))
        ]
        for key in ("gain",) if prefix else ("gain", "signed_error", "signal"):
            out[prefix + key + "_jackknife_se"] = _se([v[key] for v in leave])
    return out
