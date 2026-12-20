"""Regression checks for evaluated PATH ribbons without a Blender dependency."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from legacy_ribbons import paths, ribbons


class TestRibbons(unittest.TestCase):
    def test_trim_and_close(self):
        coords = np.array([[[2, 0, 0], [2, 0, 1], [2, 0, 2], [0, 0, 0]]], np.float32)
        tris = ribbons(coords, [2, 3, 0], .2, .1, 0, True)
        self.assertEqual(tris.shape, (3, 3, 8))
        self.assertTrue(np.isfinite(tris).all())
        np.testing.assert_allclose(tris[:, :, 0].min(), 1.8)
        np.testing.assert_allclose(tris[:, :, 0].max(), 2.2)
        np.testing.assert_allclose(tris[:, :, 3:6], np.broadcast_to([0, 1, 0], (3, 3, 3)))
        self.assertEqual(np.sum(tris[:, :, 2] == 2), 1)
        self.assertTrue(np.all(tris[:, :, 0] > 1.7))

    def test_strand_through_origin(self):
        coords = np.array([[[0, 0, -1], [0, 0, 0], [0, 0, 1]]], np.float32)
        tris = ribbons(coords, [0, 2, 0], .1, .1, 0, False)
        self.assertEqual(len(tris), 4)
        self.assertFalse(ribbons(coords * 0, [0, 2, 0], .1, .1, 0, False).size)

    def test_children_only_transform_and_budget(self):
        s = NS(type="HAIR", render_type="PATH", material=1, render_step=1, radius_scale=.1,
               shape=0, root_radius=1, tip_radius=0, use_close_tip=True)
        ps = NS(settings=s, particles=[0, 1], child_particles=[0],
                co_hair=lambda object, particle_no, step: (particle_no, 0, step))
        mod = NS(type="PARTICLE_SYSTEM", show_render=True, particle_system=ps)
        obj = NS(modifiers=[mod], material_slots=[NS(material="test")],
                 matrix_world=NS(to_3x3=lambda: NS(determinant=lambda: 8)))
        with self.assertRaisesRegex(ValueError, "budget"):
            list(paths(obj, [2, 4, 0], 3))
        (material, tris), = paths(obj, [2, 4, 0], 4)
        self.assertEqual(material, "test")
        self.assertAlmostEqual(float(tris[:, :, 0].min()), 1.9, places=6)
        self.assertAlmostEqual(float(tris[:, :, 0].max()), 2.1, places=6)
        mod.show_render = False
        self.assertEqual(list(paths(obj, [2, 4, 0], 4)), [])
