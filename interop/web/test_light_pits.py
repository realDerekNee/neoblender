"""python3 interop/web/test_light_pits.py (needs numpy)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from light_pits import REACH, pits  # noqa: E402

covered = np.zeros((64, 64), bool)
covered[4:60, 4:60] = True
light = np.where(covered[..., None], 0.5, 0.0).repeat(3, axis=2).astype(np.float32)

# A lit sheet has none, and the gaps around it aren't any.
assert not pits(light, covered).any()

# A speck and its rim are filled, and nothing else.
speck = light.copy()
speck[20, 20:23] = 0
found = pits(speck, covered)
assert found[20, 20:23].all() and found[19, 21] and found[20, 19]
assert found.sum() == 3 + 8

# Deep inside something: only the edge, as far as the light reaches.
deep = light.copy()
deep[20:50, 20:50] = 0
found = pits(deep, covered)
assert found[20, 35] and not found[35, 35]
assert found[20 + REACH - 2, 35] and not found[20 + REACH, 35]

# A dim corner is a shadow, not a speck.
dim = light.copy()
dim[20:30, 20:30] = 0.01
assert not pits(dim, covered).any()

# No light at all.
assert not pits(np.zeros_like(light), covered).any()
print("ok")
