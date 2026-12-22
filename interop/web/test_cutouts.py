"""python3 test_cutouts.py (numpy only)."""
import numpy as np

from cutouts import alpha_range, drawn_as

# Left half solid, a leaf's edge in the lower right, a slow fade in the upper right.
n = 256
y, x = np.mgrid[0:n, 0:n] + 0.5
page = np.ones((n, n), np.float32)
disc = np.clip(30 - np.hypot(x - 192, y - 64) + 0.5, 0, 1)
page[:128, 128:] = disc[:128, 128:]
page[128:, 128:] = ((x - 128) / 128)[128:, 128:]


def quad(u0, v0, u1, v1):
    a, b, c, d = (u0, v0), (u1, v0), (u1, v1), (u0, v1)
    return [(a, b, c), (a, c, d)]


wall, leaf, fade = quad(0.01, 0.01, 0.49, 0.99), quad(0.51, 0.01, 0.99, 0.49), quad(0.51, 0.51, 0.99, 0.99)
lo, hi = alpha_range(page, np.array(wall + leaf + fade))
assert (lo[:2] == 1).all() and (lo[2:4] == 0).all() and (hi[2:4] == 1).all() and (lo[4:] < 0.05).all()
# a hole of two texels in a large face is found
holed = page.copy()
holed[100:102, 40:42] = 0
assert alpha_range(holed, np.array(wall))[0].min() == 0

solid, rest, _ = drawn_as(page, np.array(wall))
assert solid.all() and rest is None
solid, rest, _ = drawn_as(page, np.array(wall + leaf))
assert solid.tolist() == [True, True, False, False] and rest == "MASK"
solid, rest, _ = drawn_as(page, np.array(wall + leaf), [0, 0, 1, 1])  # two faces of two triangles
assert solid.tolist() == [True, False] and rest == "MASK"
solid = drawn_as(page, np.array(leaf + wall), [1, 1, 2, 2], 5)[0]  # faces of other materials around them
assert solid.tolist() == [True, False, True, True, True]
solid, rest, mean = drawn_as(page, np.array(fade))
assert not solid.any() and rest == "BLEND" and 0.45 < mean < 0.55
glass = np.full((n, n), 0.3, np.float32)
assert drawn_as(glass, np.array(wall))[1] == "BLEND"
assert drawn_as(glass * 0, np.array(wall))[1] == "BLEND"
print("cutouts ok")
