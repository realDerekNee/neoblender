"""Source-independent regression tests. No benchmark inputs or rendered pixels."""
import unittest
from types import SimpleNamespace as NS

import numpy as np

from compat_math import MASK, choose, pair_coefficients, particle_index, particle_random


class GraphCases(unittest.TestCase):
    def test_delegates_every_existing_dispatch(self):
        for linked in (False, True):
            for post in (False, True):
                for lights in ([], ["FALLOFF"]):
                    entry = dict(world_input=linked, compositor=post, light_inputs=lights)
                    sentinel = object()
                    expected = "instanced" if post and linked and not lights else sentinel
                    self.assertEqual(choose(entry, lambda data: sentinel), expected)

    def test_empty_environment_combination(self):
        args = dict(world_input=True, compositor=True, light_inputs=[])
        self.assertEqual(choose(args, self.fail), "instanced")
        self.assertTrue(args["compositor"])
        self.assertTrue(args["world_input"])

    def test_particle_absent_or_child(self):
        self.assertEqual(particle_index(NS(particle_system=None)), 0)
        for i in [-1, 0, 1, 3, 4, 2**31 - 1]:
            system = NS(particles=range(4))
            self.assertEqual(particle_index(NS(particle_system=system, persistent_id=[i])),
                             i if 0 <= i < 4 else 0)

    def test_hash_vectors(self):
        for index, expected in [(0, 0xdc3d74f9), (1, 0x4b85f272), (31, 0x7d8246de),
                                (1007, 0x7d4860f9), (16777215, 0x77ae01b9)]:
            self.assertEqual(round(particle_random(index) * MASK), expected)

    def test_optical_coefficients(self):
        def op(code, x, y):
            if code == 3:
                return np.divide(x, y, out=np.zeros(3), where=(y != 0))
            return {0: np.add, 1: np.subtract, 2: np.multiply, 15: np.maximum}[code](x, y)

        rng = np.random.default_rng(101)
        for _ in range(64):
            ca, cs = rng.random(3), rng.random(3)
            for da, ds in [(0., 0.), (0., 1.), (2., 0.), (3., 5.)]:
                c, d, ac = pair_coefficients(op, 0., 1., (ca, da), (cs, ds))
                np.testing.assert_allclose(c * d, cs * ds, atol=1e-12)
                np.testing.assert_allclose(d * (1 - c) * (1 - np.sqrt(ac)), (1 - ca) * da, atol=1e-12)

    def test_extinction_zero_limit(self):
        def op(code, x, y):
            if code == 3:
                return x / y if y else 0
            return {0: x + y, 1: x - y, 2: x * y, 15: max(x, y)}[code]
        color, density, _ = pair_coefficients(op, 0, 1, (1, -1), (1, 0))
        self.assertEqual((color, density), (0, 0))


if __name__ == "__main__":
    unittest.main()
