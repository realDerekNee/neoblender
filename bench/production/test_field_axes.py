"""Offline dependency regressions for legacy shader Noise texture mapping."""
import unittest
from types import SimpleNamespace as NS

from field_axes import field_axes, noise_axes


class Inputs(list):
    def __getitem__(self, key):
        if isinstance(key, str):
            return next(s for s in self if s.name == key)
        return super().__getitem__(key)


def feed(node, name="Vector"):
    return NS(name=name, enabled=True, is_linked=True,
              links=[NS(from_node=node, from_socket=NS(name="Object"))])


def noise(x, y):
    tex = NS(translation=[0]*3, rotation=[0]*3, scale=[1]*3, use_max=False, use_min=False,
             mapping_x=x, mapping_y=y, mapping_z="Z")
    coords = NS(type="TEX_COORD", mute=False, object=None)
    return NS(type="TEX_NOISE", mute=False, texture_mapping=tex, noise_dimensions="2D",
              inputs=Inputs([feed(coords)]))


class FieldAxes(unittest.TestCase):
    def test_legacy_zxz_mapping_and_object_space(self):
        n = noise("Z", "X")
        self.assertEqual(noise_axes(n), ("Z", "X"))
        self.assertEqual(field_axes(feed(n)), (0, 2))
        self.assertEqual(field_axes(feed(noise("Y", "Z"))), (1, 2))
        self.assertEqual(field_axes(feed(noise("X", "Y"))), (0, 1))
        n.inputs[0].links[0].from_node.object = object()
        self.assertIsNone(field_axes(feed(n)))

    def test_fail_closed_on_hidden_transform_and_nonplanar_dependencies(self):
        n = noise("X", "Z")
        n.texture_mapping.scale[1] = 2.
        self.assertIsNone(field_axes(feed(n)))
        n.texture_mapping.scale[1] = 1.
        blend = NS(type="MATH", mute=False, inputs=[feed(n), feed(noise("X", "Y"))])
        self.assertIsNone(field_axes(feed(blend)))
        n.noise_dimensions = "3D"
        self.assertIsNone(field_axes(feed(n)))

    def test_constant_and_one_axis_fallback(self):
        self.assertEqual(field_axes(NS(is_linked=False)), (0, 1))
        self.assertEqual(field_axes(feed(noise("Z", "Z"))), (2, 0))
