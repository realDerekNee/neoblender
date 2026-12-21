import unittest
from types import SimpleNamespace as Node

from light_range import emission_profile


def value(x):
    return Node(is_linked=False, default_value=x)


def link(node, name="Value"):
    return Node(is_linked=True, links=[Node(from_socket=Node(node=node, name=name))])


class LightRangeTests(unittest.TestCase):
    def setUp(self):
        self.em = Node(type="EMISSION", mute=False)
        length = link(Node(type="LIGHT_PATH", mute=False), "Ray Length")
        self.ratio = Node(type="MATH", mute=False, operation="DIVIDE", inputs=[length, value(4)], use_clamp=False)
        self.mapping = Node(type="MAP_RANGE", mute=False, data_type="FLOAT", interpolation_type="SMOOTHERSTEP",
                            inputs=[link(self.ratio), value(.25), value(.75), value(0), value(1)])
        self.mix = Node(type="MIX_SHADER", mute=False, inputs=[link(self.mapping), link(self.em), value(0)])

    def test_unlinked_and_direct_emission_keep_constant_energy(self):
        for root in (None, self.em):
            self.assertEqual(emission_profile(root), (root, [0., 0., 1., 1.]))

    def test_distance_and_both_mix_orders(self):
        self.assertEqual(emission_profile(self.mix), (self.em, [1., .5, 1., 0.]))
        self.mix.inputs[1:] = self.mix.inputs[1:][::-1]
        self.assertEqual(emission_profile(self.mix), (self.em, [1., .5, 0., 1.]))

    def test_reject_partial_and_dynamic_profiles(self):
        for obj, field, bad in [(self.ratio, "operation", "MULTIPLY"), (self.mapping, "mute", True),
                                (self.mapping, "interpolation_type", "LINEAR"),
                                (self.ratio.inputs[1], "is_linked", True),
                                (self.ratio.inputs[0].links[0].from_socket, "name", "Ray Depth"),
                                (self.mix, "inputs", [link(self.mapping), link(self.em), link(self.em)])]:
            old = getattr(obj, field)
            setattr(obj, field, bad)
            with self.subTest(field=field), self.assertRaises(ValueError):
                emission_profile(self.mix)
            setattr(obj, field, old)
