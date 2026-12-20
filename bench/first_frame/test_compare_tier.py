import unittest

from compare_tier import compare_quality, sources


class ComparisonTests(unittest.TestCase):
    def test_input_identity_ignores_chart_pixels_only(self):
        key = dict(geometry={"tiles0.tga": "A", "geometry.bin": "B", "world.hdr": "C"},
                   resolution=(360, 640), camera={}, settings={}, frame=1)
        baseline = sources("bistro", key)
        key["geometry"]["tiles0.tga"] = "D"
        self.assertEqual(sources("bistro", key), baseline)
        key["geometry"]["world.hdr"] = "E"
        self.assertNotEqual(sources("bistro", key), baseline)
        del key["geometry"]["geometry.bin"]
        with self.assertRaises(ValueError):
            sources("bistro", key)

    def test_neither_reference_can_hide_a_detail_regression(self):
        a = dict(qualifies=True, digest="old", scores=[[20, .8, 5], [20, .8, 5]])
        b = dict(qualifies=True, digest="new", scores=[[21, .9, 7], [21, .9, 4.9]])
        result = compare_quality([a]*3, [a, b, b])
        self.assertFalse(result["same_pixels"])
        self.assertFalse(result["no_drop"])
        result = compare_quality([a]*3, [a, a, dict(a, qualifies=False)])
        self.assertEqual(result["qualified"]["B"], 2)
        self.assertTrue(result["no_drop"])
        with self.assertRaises(ValueError):
            compare_quality([a]*3, [a]*2)
        with self.assertRaises(ValueError):
            compare_quality([a]*3, [dict(a, scores=[[20, .8, 5]])]*3)
