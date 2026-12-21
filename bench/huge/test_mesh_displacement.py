import sys
import unittest
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

import numpy as np

from mesh_displacement import displace_mesh


class DisplacementTests(unittest.TestCase):
    def test_displaced_boundary_and_raw_cache(self):
        output = Box(inputs={"Displacement": Box(is_linked=True)})
        mat = Box(name="test", displacement_method="BOTH", node_tree=Box(get_output_node=lambda _: output))
        plain = Box(displacement_method="BUMP")
        points = np.zeros((4, 3), dtype=np.float32)
        loops = np.array([[0, 1, 2], [1, 2, 3]])
        normals = np.array([[0., 0., 1.]] * 4, dtype=np.float32)
        groups = [(mat, loops[:1]), (plain, loops[1:])]
        with patch.dict(sys.modules, surface_maps=Mock(
            displacement_graph=lambda *a, **k: True,
            displaced_points=lambda p, n, g: p + .25 * n,
        )):
            moved, count = displace_mesh(points, np.arange(4), groups, lambda: normals)
        self.assertEqual(count, 3)
        np.testing.assert_array_equal(moved[:, 2], [.25, .25, .25, 0])
        self.assertFalse(points.any())
        unchanged, count = displace_mesh(points, np.arange(4), groups[1:], None)
        self.assertIs(unchanged, points)
        self.assertEqual(count, 0)
