"""python3 interop/web/test_looks.py (needs numpy)"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from looks import head_on_tint, material_means  # noqa: E402


class Looks(unittest.TestCase):
    def test_the_default_level_adds_nothing(self):
        self.assertIsNone(head_on_tint(0.5))
        self.assertIsNone(head_on_tint(0.505))

    def test_level_scales_what_is_mirrored_head_on(self):
        self.assertEqual(head_on_tint(0.25), (0.5, 0.5, 0.5))
        self.assertEqual(head_on_tint(1.0), (2.0, 2.0, 2.0))  # a mirror puddle; glTF takes colour factors over 1
        self.assertEqual(head_on_tint(0.0), (0.0, 0.0, 0.0))

    def test_tint_is_kept(self):
        self.assertEqual(head_on_tint(0.5, (1.0, 0.5, 0.25)), (1.0, 0.5, 0.25))

    def test_means_are_each_materials_own(self):
        ids = np.array([[1, 1, 2], [2, 0, 3]], np.float32)
        v = np.zeros((2, 3, 3), np.float32)
        v[ids == 1] = (0.1, 1, 0.2)
        v[0, 2], v[1, 0] = (0.2, 0, 0.4), (0.4, 0, 0.6)
        v[1, 1] = 99  # nobody's texel
        got = material_means(v, ids, ["skin", "cloth", "wood", "unseen"],
                             {"skin": ["level"], "cloth": ["level", "rough"], "unseen": ["level"]}, ("level", "coat", "rough"))
        self.assertEqual(sorted(got), ["cloth", "skin"])
        self.assertAlmostEqual(got["skin"]["level"], 0.1, places=5)
        self.assertAlmostEqual(got["cloth"]["level"], 0.3, places=5)
        self.assertAlmostEqual(got["cloth"]["rough"], 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
