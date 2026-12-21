"""Dependency-free regression fixtures for the registry, displacement and lamp graphs."""
import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Box

import numpy as np

here = Path(__file__).resolve()
root = here.parents[2] if here.parent.name == 'integrated' else (Path('.integrate/rr18/src')).resolve()
sys.path.insert(0, str(root / 'bench/huge/bridge'))
from node_graph import Compiler, Unsupported
from sky_coefficients import coefficients


def node(t, inputs=None, **kw):
    return Box(type=t, inputs=inputs or {}, mute=False, **kw)


def socket(value=0., n=None, key='Value', kind='VALUE'):
    source = Box(node=n, type=kind, name=key)
    source.as_pointer = lambda: id(source)
    return Box(is_linked=n is not None, links=[Box(from_socket=source, from_node=n)], type='VALUE', default_value=value)


def ramp(reach=4., flip=False):
    light = node("LIGHT_PATH")
    div = node("MATH", [socket(n=light, key="Ray Length"), socket(reach)], operation="DIVIDE")
    bounds = {k: socket(float(k.endswith("Max"))) for k in ("From Min", "From Max", "To Min", "To Max")}
    bounds[0] = socket(n=div)
    remap = node("MAP_RANGE", bounds, interpolation_type="SMOOTHERSTEP", data_type="FLOAT", clamp=True)
    pair = [socket(n=node("EMISSION")), socket()]
    return node("MIX_SHADER", [socket(n=remap)] + (pair[::-1] if flip else pair))


def rules():
    source = (root / "bench/huge/instanced.py").read_text()
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("distance_source", "emission_law")]
    env = dict(np=np, source=lambda s: s.links[0].from_node if s.is_linked else None, active=lambda tree, _: tree)
    exec(compile(tree, "instanced.py", "exec"), env)
    return Box(**env)


class Cases(unittest.TestCase):
    def test_light_units_and_orientation(self):
        rule = rules()
        for reach in (0.25, 1., 11.):
            for flip in (True, False):
                emission, law = rule.distance_source(ramp(reach, flip))
                self.assertEqual(emission.type, "EMISSION")
                self.assertEqual(law, [reach, 3., float(not flip), 0.])

    def test_unsupported_falloff_is_not_silently_constant(self):
        rule = rules()
        for example in (ramp(-3), ramp(float("inf")), ramp(0)):
            with self.assertRaises(ValueError):
                rule.emission_law(Box(node_tree=example, name='invalid'))
        graph = ramp()
        graph.inputs[2] = socket(n=node('EMISSION'))
        self.assertIs(rule.distance_source(graph)[0], graph)

    def test_quadratic(self):
        law = node('LIGHT_FALLOFF', {'Strength': socket(3.), 'Smooth': socket(.24)})
        strength = socket(n=law, key='Quadratic')
        bulb = Box(node_tree=node('EMISSION', [socket(), strength]), name='test')
        rule = rules()
        self.assertEqual(rule.emission_law(bulb)[1:], ([0., 0., 0., .24], 3.))
        strength.links[0].from_socket.name = 'Linear'
        with self.assertRaises(ValueError):
            rule.emission_law(bulb)

    def test_bump_shared_and_scoped(self):
        graph = Compiler(None, {})
        graph.instanced = True
        bump = node('BUMP', {k: socket(1.) for k in ('Strength', 'Distance', 'Normal', 'Height')}, invert=False)
        output = socket(n=bump, kind='VECTOR')
        before = graph.input(output)
        heights = graph.displacement_heights(output)
        self.assertEqual(len(set(heights)), 3)
        self.assertNotIn(before, heights)
        self.assertEqual(graph.input(output), before)
        self.assertEqual(sum(z[0]=='bump' for z in graph.ops), 1)
        with self.assertRaises(Unsupported):
            graph.input(output, 1)

    def test_analytic_daylight(self):
        for elevation in ([0, 0, 1], [0., 1., -.3], [1., 1., .25]):
            a, b, middle = [np.array(coefficients(elevation, t, .4)) for t in (9., 10., 9.5)]
            self.assertEqual(a.shape, (11,4))
            self.assertTrue(np.isfinite(middle).all())
            np.testing.assert_allclose(middle, (a+b)*.5, atol=1e-11)
            np.testing.assert_allclose(np.linalg.norm(a[0]), 1.)
        with self.assertRaises(ValueError):
            coefficients([0,0,0], 3., .3)


if __name__ == '__main__':
    unittest.main()
