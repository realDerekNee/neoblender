"""Offline fidelity of signed display gradients on a registered native crop."""

import numpy as np


def projection_terms(image, reference):
    """Inner product and energy, including only pairs within the window."""
    if (
        image.shape != reference.shape
        or reference.ndim != 3
        or reference.shape[2] != 3
        or min(reference.shape[:2]) < 2
        or image.dtype != np.uint8
        or reference.dtype != np.uint8
    ):
        raise ValueError("expected two native RGB8 crops")
    numerator = energy = 0
    for axis in (0, 1):
        ref = np.diff(reference.astype(np.int32), axis=axis)
        test = np.diff(image.astype(np.int32), axis=axis)
        numerator += int((test * ref).sum(dtype=np.int64))
        energy += int((ref * ref).sum(dtype=np.int64))
    if not energy:
        raise ValueError("flat reference has no measurable gradient")
    return numerator, energy


def edge_check(neo, cycles, reference):
    """Cycles calibrates the reference, never the threshold."""
    a, energy = projection_terms(neo, reference)
    b, _ = projection_terms(cycles, reference)
    return dict(
        neo_dot=a,
        cycles_dot=b,
        ref_energy=energy,
        neo_gain=a / energy,
        cycles_gain=b / energy,
        sharp=10 * a >= 9 * energy,
    )
