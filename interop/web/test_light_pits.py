"""python3 interop/web/test_light_pits.py (needs numpy)"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from light_pits import pits  # noqa: E402

covered = np.zeros((64, 64), bool)
covered[4:60, 4:60] = True
light = np.where(covered[..., None], 0.5, 0.0).repeat(3, axis=2).astype(np.float32)

# A lit sheet has none, and the gaps around it aren't any.
assert not pits(light, covered).any()

# A speck and its rim are filled, a texel beside it that was half in the dark too, and nothing else.
speck = light.copy()
speck[20, 20:23] = 0
found = pits(speck, covered)
assert found[20, 20:23].all() and found[19, 21] and found[20, 19]
assert found.sum() == 3 * 5
speck[23, 21] = 0.1
found = pits(speck, covered)
assert found[23, 21] and found.sum() == 3 * 5 + 1

# A row of them, as along a fold.
fold = light.copy()
fold[30:32, 10:50:3] = 0
assert pits(fold, covered)[30:32, 10:50:3].all()

# What something stands on stays black, and so does the shadow around it.
under = light.copy()
under[20:45, 20:45] = 0
under[19, 20:45] = 0.05
found = pits(under, covered)
assert not found[22:43, 22:43].any() and not found[19, 25:40].any()

# A dim corner is a shadow, not a speck.
dim = light.copy()
dim[20:30, 20:30] = 0.01
assert not pits(dim, covered).any()

# No light at all.
assert not pits(np.zeros_like(light), covered).any()
print("ok")
