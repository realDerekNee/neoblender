import unittest

import numpy as np

from near_light import small_islands, smooth


class NearLight(unittest.TestCase):
    def test_smooth(self):
        """Two sheets back to back, cut into pieces strewn over the page, one lit 1 with a dark half, the other 5."""
        rng = np.random.default_rng(0)
        side, h = 128, 256
        y, x = np.divmod(np.arange(side * side), side)
        flat = np.stack([x, y, np.zeros_like(x)], -1) * 0.01
        place = np.concatenate([flat, flat])
        normal = np.concatenate([np.tile([0, 0, 1.0], (len(x), 1)), np.tile([0, 0, -1.0], (len(x), 1))])
        true = np.concatenate([np.where(x < side // 2, 1.0, 0.1), np.full(len(x), 5.0)])
        noisy = true[:, None] * rng.gamma(4, 1 / 4, (len(true), 3))
        noisy[rng.integers(0, len(true), 20)] = 500  # fireflies
        spread = rng.permutation(h * h)[: len(true)]

        def page(v, w=3):
            a = np.zeros((h * h, w), np.float32)
            a[spread] = v
            return a.reshape(h, h, w)

        light = page(noisy)
        texel = page(np.full((len(true), 1), 0.01), 1)[..., 0]
        got = smooth(light, page(place), page(normal), texel).reshape(-1, 3)[spread]
        front, back = got[: len(x)], got[len(x):]
        lit, dark = (x > 8) & (x < side // 2 - 9), x > side // 2 + 9
        for part, value in ((front[lit], 1), (front[dark], 0.1), (back, 5)):
            self.assertLess(abs(part.mean() / value - 1), 0.05)
            self.assertLess(np.quantile(np.abs(part / value - 1), 0.95), 0.25)  # it was 1.0
        whole = smooth(light, page(place), page(normal), np.zeros((h, h)))
        np.testing.assert_array_equal(whole, light)

    def test_small_islands(self):
        """A 100 texel square of two triangles and a 10 texel one, on a page of 1000."""
        def square(at, s):
            q = np.array([(0, 0), (1, 0), (1, 1), (0, 0), (1, 1), (0, 1)]) * s + at
            return q / 1000

        uv = np.concatenate([square(100, 100), square(500, 10)])
        face = np.repeat(np.arange(4), 3)
        got = small_islands(np.array([0, 0, 2, 2]), uv, face, np.array([2.0, 2.0, 0.02, 0.02]), 1000)
        np.testing.assert_allclose(got, [0, 0, 0.02, 0.02], rtol=1e-5)


unittest.main()
