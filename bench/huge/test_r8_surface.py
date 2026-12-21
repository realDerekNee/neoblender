"""Regression tests for the independent two-level material export."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as Box
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(HERE / "bridge"), str(HERE), *sys.path]):
    from atlas_surface import Surface
    from node_graph import Unsupported


class TestSurface(unittest.TestCase):
    def setUp(self):
        self.atlas = Mock()
        self.bindings = {}
        self.im = Box(
            name="test",
            name_full="test",
            source="FILE",
            has_data=False,
            colorspace_settings=Box(name="sRGB"),
            as_pointer=lambda: 72,
        )
        self.node = Box(
            name="Texture",
            image=self.im,
            extension="REPEAT",
            interpolation="Linear",
            projection="FLAT",
            projection_blend=0.0,
            outputs={"Alpha": Box(is_linked=False)},
        )

    def surface(self, previous=None):
        return Surface(HERE, {}, self.atlas, self.bindings, previous)

    def test_shifted_coordinate_width_survives_instancing_and_rest_remap(self):
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            from generated_coords import bind_generated
        c = self.surface()
        middle = c.coord("Generated")
        narrow = c.coord("Generated", 1)
        c.bump_width = 0.5
        self.assertEqual(c.coord("Generated"), middle)
        wide = c.coord("Generated", 1)
        self.assertNotEqual(narrow, wide)
        self.assertEqual(c.coord("Generated", 1), wide)
        m = {"node_graph": {"ops": c.ops}, "channels": []}
        bind_generated(m)
        ops = m["node_graph"]["ops"]
        self.assertEqual(ops[middle], ["channel_data", 0, [], []])
        self.assertEqual(ops[narrow], ["channel_data", 5, [], [(0.1, 0, 0, 0)]])
        self.assertEqual(ops[wide], ["channel_data", 5, [], [(0.5, 0, 0, 0)]])

    def test_sky_material_rejects_missing_evaluator_before_scale_lookup(self):
        sky = Box(type="TEX_SKY", mute=False, inputs={"Vector": Box(is_linked=False)})
        with self.assertRaisesRegex(Unsupported, "^TEX_SKY requires a dedicated texture evaluator"):
            self.surface().output(Box(node=sky, name="Color"), 0)

    def test_sky_material_preserves_direction_and_interpolates_xyz(self):
        sky = Box(type="TEX_SKY", mute=False, sky_type="HOSEK_WILKIE",
                  inputs={"Vector": Box(is_linked=False)}, sun_direction=[1, 0, 0],
                  ground_albedo=0.0, turbidity=1.0)
        def coefficients():
            c = self.surface()
            i = c.output(Box(node=sky, name="Color"), 0)
            op, mode, inputs, rows = c.ops[i]
            self.assertEqual((op, mode, len(rows)), ("hosek_sky", 0, 11))
            self.assertEqual(c.ops[inputs[0]][:2], ["coord", 0])
            return rows
        first = coefficients()
        self.assertEqual(first[0], (1., 0., 0., 0.))
        self.assertAlmostEqual(first[1][0], -1.117001)
        self.assertAlmostEqual(first[10][0], 1.560219 * 6.2831853 / 683)
        sky.turbidity = 2.
        second = coefficients()
        sky.turbidity = 1.25
        for a, b, c in zip(first, second, coefficients()):
            self.assertAlmostEqual(.75 * a[1] + .25 * b[1], c[1])
        sky.sun_direction, sky.turbidity, sky.ground_albedo = [0, 0, 1], 10., 1.
        self.assertEqual(coefficients()[0], (0., 0., 1., 0.))

    def test_nested_bump_translates_height_samples_before_texture_evaluation(self):
        c = self.surface()
        def value(v):
            return Box(is_linked=False, default_value=v)
        uv = Box(node=Box(type="NEW_GEOMETRY", mute=False), name="Position",
                 type="VECTOR", as_pointer=lambda: 3)
        height = Box(is_linked=True, links=[Box(from_socket=uv)], type="VALUE")
        bump = Box(type="BUMP", mute=False, invert=False, inputs={
            "Height": height, "Filter Width": value(0.25), "Strength": value(1),
            "Distance": value(2), "Normal": value([0, 0, 0])})
        c.bump_width = 0.5
        idx = c.output(Box(node=bump), 1)
        op, _, args, payload = c.ops[idx]
        self.assertEqual((op, payload, c.bump_width), ("bump", [(0.25, 0, 0, 0)], 0.5))

        def offset(i):
            op, mode, ids, data = c.ops[i]
            if op == "scalar":
                return offset(ids[0])
            if op == "coord":
                return {3: (0, 0), 35: (data[0][0], 0), 67: (0, data[0][0])}[mode] if data else (0, 0)
            self.assertEqual(op, "vector")
            return tuple(x + (-1 if mode else 1) * y for x, y in zip(offset(ids[0]), offset(ids[1])))

        self.assertEqual([offset(i) for i in args[:3]], [(0.5, 0), (0.75, 0), (0.5, 0.25)])
        idx = c.output(Box(node=bump), (0.25, 0.75))
        self.assertEqual([offset(i) for i in c.ops[idx][2][:3]], [(0.25, 0.75), (0.5, 0.75), (0.25, 1)])

    def test_missing_file_on_first_capture_and_edit(self):
        self.atlas.layout.return_value = (0, 0, False)
        for previous in (None, {}):
            c = self.surface(previous)
            color = c.image(self.node, c.zero, False)
            self.assertEqual(c.ops[color][3][0], (1, 0, 1, 1))
            self.assertEqual(c.image(self.node, c.zero, True), c.one)
            self.assertEqual(c.issues, ["missing Image Texture test"])
            self.assertFalse(c.images)
            self.assertFalse(self.bindings)
        self.atlas.store.assert_not_called()

    @patch.dict(os.environ, NB_PACK_IMAGES="1")
    def test_only_resolved_images_allocate_once(self):
        self.atlas.layout.return_value = (1, 1, False)
        c = self.surface()
        for alpha in (True, False):
            op = c.image(self.node, c.zero, alpha)
            self.assertEqual(c.ops[op][0], "image8")
            self.assertEqual(c.ops[op][3][0], [0, 1, 1, 0.0])
        self.assertEqual(self.bindings, {"test": (0, 256, True)})
        self.atlas.store.assert_called_once()
        edit = self.surface({"test": [7, 256, True]})
        op = edit.image(self.node, edit.zero, False)
        self.assertEqual(edit.ops[op][3][0][0], 7)
        self.atlas.store.assert_called_once()
        for prev in ({}, {"test": [7, 256, False]}, {"test": [7, 512, True]}):
            with self.assertRaisesRegex(ValueError, "capture again"):
                self.surface(prev).image(self.node, c.zero, False)

    def test_eevee_only_keeps_opaque_coverage_and_mix_weight(self):
        c = self.surface()
        branch = c.literal(0.25)
        c.shader(Box(type="EEVEE_SPECULAR", mute=False), branch)
        [(kind, mode, args)] = c.leaves
        self.assertEqual((kind, mode, c.lobes), (1, 0, 1))
        self.assertEqual((args[0], args[1], args[7]), (branch, c.zero, c.one))
        with self.assertRaises(Unsupported):
            c.shader(Box(type="EEVEE_SPECULAR", mute=True), c.one)

    def test_eevee_branch_preserves_authored_emission_even_when_not_sampled(self):
        def linked(n):
            return Box(
                is_linked=True, links=[Box(from_node=n, from_socket=Box(node=n))]
            )

        class Inputs(list):
            def __getitem__(self, key):
                if key == "Displacement":
                    return Box(is_linked=False)
                return super().__getitem__(key)

        emission = Box(
            type="EMISSION",
            mute=False,
            inputs={
                "Color": Box(is_linked=False, default_value=[1, 0.5, 0.75, 1]),
                "Strength": Box(is_linked=False, default_value=0.4),
            },
        )
        mixed = Box(
            type="ADD_SHADER",
            mute=False,
            inputs=[linked(Box(type="EEVEE_SPECULAR", mute=False)), linked(emission)],
        )
        output = Box(
            type="OUTPUT_MATERIAL",
            is_active_output=True,
            target="CYCLES",
            inputs=Inputs([linked(mixed), Box(is_linked=False)]),
        )
        for mode in ("AUTO", "NONE", "FRONT"):
            c = self.surface()
            material = Box(
                node_tree=Box(nodes=[output]), cycles=Box(emission_sampling=mode)
            )
            compiled = c.compile(mixed, material)
            self.assertEqual("emission" in compiled, mode == "FRONT")
            self.assertEqual([entry[0] for entry in c.leaves], [1, 7])
            self.assertEqual(c.leaves[1][2][24], c.literal(0.4))
