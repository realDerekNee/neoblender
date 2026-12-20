"""Scalar checks for post-clamp conditioning and queue metadata. No rendering."""

import unittest
from itertools import product

from ten_media import allows_glass


def clip(x, bound):
    return x if bound == 0 else min(x, bound)


class Survival(unittest.TestCase):
    def test_joint_weight_is_applied_after_clamping(self):
        for p, q, x, y, c in product(
            [0.05, 0.37, 1.0], [0.003, 0.8, 1.0], [0.007, 15.0], [0.12, 170.0], [0.0, 0.02, 1.0, 10.0]
        ):
            # An incoming lamp hit is evaluated before the second roulette.
            first = clip(x / p, c)
            second = clip(y / (p * q), c)
            paths = p * (1 - q) * first + p * q * (first + second)
            marginal = p * first + (p * q) * second
            self.assertAlmostEqual(paths, marginal, places=11)
            # For binary shadow visibility, the second clamp must be inert.
            self.assertAlmostEqual(clip((p * q) * second, c), (p * q) * second)
            # Native delayed visibility may be fractional.
            for vis in (0.0, 0.3, 1.0):
                raw = y / (p * q)
                self.assertAlmostEqual(clip(p * q * raw * vis, p * q * c), p * q * clip(raw * vis, c))
        self.assertNotEqual(clip(3.0, 1.0), 0.5 * clip(3.0 / 0.5, 1.0))

    def test_mask_at_resume_does_not_alias_step_or_mis(self):
        for mask, previous, step in product(range(64), range(2), range(96)):
            bits = mask | (previous << 6) | (step << 8)
            self.assertEqual((bits & 63, (bits >> 6) & 1, bits >> 8), (mask, previous, step))

    def test_observer_uses_material_not_name(self):
        for name in ("water", "opaque", ""):
            for k, w, t, result in [
                (0, 1, 0, 0),
                (3, 1, 0, 1),
                (3, 0, 2, 0),
                (0, 1, 2, 1),
                (2, 1, 2, 0),
                (4, 1, 0, 1),
            ]:
                graph = {
                    "version": 2,
                    "ops": [["constant", 0, [], [[0]]], ["constant", 0, [], [[1]]], ["coord", 0, [], []]],
                    "leaves": [[k, 1, [w, 0, 0, 0, 0, 0, t]]],
                }
                self.assertEqual(allows_glass({"materials": [{"name": name, "node_graph": graph}]}), result)


if __name__ == "__main__":
    unittest.main()
