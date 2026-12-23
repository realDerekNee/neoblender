import unittest

from film_parts import validate


def part(a, b):
    return dict(first=a, stop=b, times=[1.0] * (b - a), seconds=b - a + 1, render=b - a, device=["M"],
                blender="5.3", input_sha256="scene", script_sha256="code", head="commit", source="s", spp=96)


class Segments(unittest.TestCase):
    def test_exactly_once(self):
        self.assertEqual(validate([part(0, 90), part(90, 181)]), [1.0] * 181)
        for start, stop in [(91, 181), (89, 181), (90, 180), (90, 182)]:
            with self.assertRaises(ValueError):
                validate([part(0, 90), part(start, stop)])

    def test_same_run(self):
        for field in ["device", "blender", "input_sha256", "script_sha256", "head", "source", "spp"]:
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate([part(0, 90), part(90, 181) | {field: "different"}])

    def test_wall_and_frames(self):
        for item in [dict(times=[1]), dict(seconds=89), dict(render=44), dict(device=[]),
                     dict(seconds=float("nan")), dict(times=[1] * 90 + [float("inf")])]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                validate([part(0, 90), part(90, 181) | item])
