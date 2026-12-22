"""python3 test_density.py (numpy only)."""
import numpy as np

from density import HIDDEN, TURNED, claimed_twice, face_weights, grid, shorten, split_pages, uv_islands

# two quads side by side sharing an edge in the unwrap, a third that shares the edge on the mesh but not there
vert = [0, 1, 2, 3, 1, 4, 5, 2, 4, 6, 7, 5]
uv = [(0, 0), (1, 0), (1, 1), (0, 1), (1, 0), (2, 0), (2, 1), (1, 1), (5, 5), (6, 5), (6, 6), (5, 6)]
face = np.repeat([0, 1, 2], 4)
assert uv_islands(vert, uv, face, 3).tolist() == [0, 0, 2]
# a long strip joins up whatever its order
n = 500
v = np.array([(i, i + 1, i + 1 + n * 2, i + n * 2) for i in np.random.default_rng(1).permutation(n)])
assert (uv_islands(v.ravel(), np.column_stack([v.ravel(), v.ravel()]) / 5000, np.repeat(np.arange(n), 4), n) == 0).all()

inf = np.inf
label = np.array([0, 0, 0, 0, 0, 5, 6])
w = face_weights(label, np.array([9, 2, 3, 4, 5, inf, 10.0]), np.array([1, 2, 3, 4, 5, 4, 8.0]), True)
assert np.allclose(w[:5], 1 / 3), w  # the second nearest of five
assert np.isclose(w[5], TURNED / 4) and np.isclose(w[6], 1 / 10)
assert np.allclose(face_weights(label, np.full(7, inf), np.full(7, 2.0), False), HIDDEN / 2)

d = grid((0, 0, 0), (0, 2, 0), (0, 0, 1), 0.5, 2.0, 4, 2, spread=1.0)
assert d.shape == (8, 3) and (d[:4, 2] > 0).all() and (d[4:, 2] < 0).all()  # rows from the top
assert (d[::4, 0] < 0).all() and np.allclose(d[0] / d[0][1], (-0.75, 1, 0.25))
# A strip 100 long and 1 wide among a hundred squares of 1: it alone gives way, and the rest fill the page.
f = shorten(np.r_[100, np.ones(100)], np.r_[100, np.ones(100)])
assert np.isclose(f[1:], 1).all() and f[0] < 0.2
scale = np.sqrt(0.5 / (100 * f[0] ** 2 + 100))
assert np.isclose(100 * f[0] * scale, 0.9, rtol=0.01)
assert (shorten(np.ones(9), np.ones(9)) == 1).all()
# A square of two triangles, a small one on it and one beside it: a sixteenth of the big one is claimed twice.
sq = np.array([[(0, 0), (1, 0), (1, 1)], [(0, 0), (1, 1), (0, 1)]], float)
tri = np.concatenate([sq * 0.5, sq * 0.125 + 0.25, sq * 0.25 + (0.6, 0.6)])
assert np.isclose(claimed_twice(tri, [0, 0, 1, 1, 2, 2], 512), (1 / 64) / (1 / 4 + 1 / 16), rtol=0.03)
assert claimed_twice(tri, [0, 0, 0, 0, 1, 1], 512) == 0 and claimed_twice(tri[:0], [], 512) == 0
# Three planes ask for most of it: they take a page, the rest the other. Without such ones, equal pages.
p = split_pages(np.r_[1.0, 50, 30, 10, np.ones(96) * 0.1], 2)
assert p[1:4].tolist() == [0, 0, 1] or p[1:4].tolist() == [0, 0, 0]
assert p[0] == 1 and (p[4:] == 1).all()
p = split_pages(np.ones(100), 2)
assert (p == 0).sum() == 50
assert (split_pages([5.0, 1, 1], 1) == 0).all()
print("OK")
