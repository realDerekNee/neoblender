"""Validate native crops and expose the shared edge gate to external replays."""

import numpy as np
from detail_gate import sharpness


def edge_check(neo, cycles, reference):
    """Give self-contained receipts for the shared RGB projection."""
    for frame in (neo, cycles, reference):
        if (
            frame.shape != reference.shape
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError("expected native RGB8 crops")
    result = sharpness(neo, cycles, reference)
    if not result["reference_dot"]:
        raise ValueError("flat reference has no measurable gradient")
    return dict(
        neo_dot=result["neo_dot"],
        cycles_dot=result["cycles_dot"],
        ref_energy=result["reference_dot"],
        neo_gain=result["neo_projection"],
        cycles_gain=result["cycles_projection"],
        sharp=result["sharpness_pass"],
    )
