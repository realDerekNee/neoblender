import unittest
from unittest.mock import patch

import numpy as np

import render_tangent


class SphericalTangentTests(unittest.TestCase):
    def test_cycles_axes_poles_and_origin(self):
        p = np.array([
            [1, 0, 0], [0, 2, 0], [-3, 0, 0], [0, 0, 1], [0, 0, -1],
            [0, 0, 0], [0, 1, 1],
        ], dtype=np.float32)
        expected = [[.25, .5], [.5, .5], [.75, .5], [0, 1], [0, 0], [0, 0], [.5, .75]]
        with np.errstate(all="raise"):
            np.testing.assert_allclose(render_tangent.spherical_uv(p), expected, atol=1e-6)

    def test_mikk_runs_once_across_slots_and_preserves_split_corners(self):
        p = np.eye(3, dtype=np.float32)
        cn = np.array([1, 0, 2, 0, 1, 2])
        normals = np.arange(18).reshape(6, 3)
        groups = [(None, np.array([[1, 0, 2], [1, 2, 5]])), (None, np.array([[3, 4, 5]]))]
        ordered = np.array([1, 0, 2, 1, 2, 5, 3, 4, 5])
        frame = np.arange(36).reshape(9, 4)
        with patch.object(render_tangent, "mikk_on_render_triangles", return_value=frame) as mikk:
            first, second = render_tangent.spherical_tangents(p, cn, normals, groups)
        mikk.assert_called_once()
        positions, ids, ns, uv = mikk.call_args.args
        self.assertIs(positions, p)
        np.testing.assert_array_equal(ids, cn[ordered])
        np.testing.assert_array_equal(ns, normals[ordered])
        np.testing.assert_array_equal(uv, render_tangent.spherical_uv(p)[ids])
        np.testing.assert_array_equal(first, frame[:6])
        np.testing.assert_array_equal(second, frame[6:])
