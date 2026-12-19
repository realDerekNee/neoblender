"""Independent fixtures and sampled branch checks for the event enumerator."""

import unittest
import numpy as np
from replay import sweep, intervals, box


def data(x, end, light=1, tp=0.25):
    r = np.zeros((len(x), 24))
    r[:, 0] = x
    r[:, 3] = 1
    r[:, 6] = end
    r[:, 7] = tp
    r[:, 10] = light
    r[:, 13] = tp * light
    r[:, 16] = tp * light
    r[:, 19] = 2
    return r


def setup():
    shell = dict(
        shell_center=[0] * 3,
        shell_size=[4] * 3,
        center=[0] * 3,
        size=[2] * 3,
        scatter=[0] * 3,
        absorb=[0] * 3,
    )
    return dict(
        fog_box=dict(center=[0] * 3, size=[8] * 3, liquid=shell), fog_color=[1] * 3, fog_density=1e-14
    )


class Cases(unittest.TestCase):
    def test_chronology(self):
        env = setup()
        a = data([-5, -1.5, 1.5, 2.5, 2.5], [10, 6.5, 1, 0.5, 2])
        n, route, off, _, full, physical, prob = sweep(a, env)
        np.testing.assert_array_equal(n, [6, 4, 1, 0, 1])
        np.testing.assert_array_equal(route, [1234321, 34321, 32, 2, 21])
        np.testing.assert_allclose(physical, off)
        np.testing.assert_allclose(full[:, 0], np.array([1, 1, np.sqrt(0.5), 0.5, 1]) * 0.25)
        np.testing.assert_allclose(prob[:, 0], [0.25 ** (1 - 2 ** (-k)) for k in (6, 4, 2, 1, 1)])

    def test_clamp_order(self):
        env = setup()
        r = data([1.5, 2.5, -5], [1, 0.5, 10], 200)
        _, _, off, _, full, _, prob = sweep(r, env)
        np.testing.assert_allclose(off[:, 0], 30)
        np.testing.assert_allclose(full[:, 0], 30 * prob[:, 0])
        self.assertAlmostEqual(full[0, 0], 30 * 0.5 * np.sqrt(0.5))

    def test_sampled_null_surfaces(self):
        env = setup()
        rng = np.random.default_rng(3847)
        for x, length, count, lamp in [(-5, 10, 6, False), (1.5, 1, 1, True), (2.5, 0.5, 0, True)]:
            for light in (1.0, 200.0):
                active = np.ones(200000, bool)
                tp = 0.25
                for _ in range(count):
                    survive = np.sqrt(tp)
                    active &= rng.random(len(active)) < survive
                    tp /= survive
                if lamp:
                    active &= rng.random(len(active)) < np.sqrt(tp)
                mc = active.mean() * min(light * tp, 30.0)
                exact = sweep(data([x], [length], light), env)[4][0, 0]
                self.assertLess(abs(mc / exact - 1), 0.015)

    def test_rgb(self):
        env = setup()
        env["fog_density"] = 0.4
        env["fog_color"] = [0, 0.5, 1]
        env["fog_box"]["liquid"]["absorb"] = [0.9, 0.3, 0.1]
        env["volume_bounces"] = 2
        r = data([-5], [10])
        r[:, 7:10] = 0.25
        r[:, 10:13] = 1
        physical = sweep(r, env)[5]
        np.testing.assert_allclose(physical, [0.25 * np.exp(-np.array([1.8, 1.4, 1.8]))])


if __name__ == "__main__":
    unittest.main()
