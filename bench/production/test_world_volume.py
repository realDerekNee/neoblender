"""Exercise the Blender socket contract without starting a render."""

from types import SimpleNamespace as Obj
import unittest

from world_volume import scatter


def source(node):
    return Obj(is_linked=True, links=[Obj(from_node=node, is_muted=False, is_valid=True)])


def medium():
    values = dict(Color=(0.8, 0.7, 0.6, 1.0), Density=0.02, Anisotropy=-0.4)
    return Obj(
        type="VOLUME_SCATTER",
        mute=False,
        inputs={name: Obj(is_linked=False, default_value=x) for name, x in values.items()},
    )


def output(node, target="ALL", active=True):
    return Obj(
        type="OUTPUT_WORLD",
        is_active_output=active,
        target=target,
        mute=False,
        inputs={"Volume": source(node)},
    )


class TestWorldScatter(unittest.TestCase):
    def test_cycles_target_wins_over_generic_and_inactive(self):
        m = medium()
        tree = Obj(nodes=[output(None), output(None, "CYCLES", False), output(m, "CYCLES")])
        self.assertEqual(scatter(tree), dict(color=[0.8, 0.7, 0.6], density=0.02, anisotropy=-0.4))

    def test_unconnected_or_disabled(self):
        end = output(medium())
        tree = Obj(nodes=[end])
        end.inputs["Volume"].links[0].is_muted = True
        self.assertIsNone(scatter(tree))
        end.inputs["Volume"].is_linked = False
        self.assertIsNone(scatter(tree))
        self.assertIsNone(scatter(None))

    def test_reroute_and_cycle(self):
        r = Obj(type="REROUTE", inputs=[source(medium())])
        tree = Obj(nodes=[output(r)])
        self.assertAlmostEqual(scatter(tree)["density"], 0.02)
        r.inputs[0] = source(r)
        with self.assertRaisesRegex(ValueError, "cyclic"):
            scatter(tree)

    def test_unsupported_inputs_are_reported(self):
        for prop in ["Anisotropy", "Density", "Color"]:
            m = medium()
            m.inputs[prop].is_linked = True
            with self.subTest(prop=prop), self.assertRaisesRegex(ValueError, "varying"):
                scatter(Obj(nodes=[output(m)]))
        m = medium()
        m.inputs["Density"].default_value = float("nan")
        with self.assertRaisesRegex(ValueError, "coefficients"):
            scatter(Obj(nodes=[output(m)]))
        m = medium()
        m.phase = "RAYLEIGH"
        with self.assertRaisesRegex(ValueError, "phase"):
            scatter(Obj(nodes=[output(m)]))
        with self.assertRaisesRegex(ValueError, "unsupported world volume"):
            scatter(Obj(nodes=[output(Obj(type="VOLUME_ABSORPTION"))]))
