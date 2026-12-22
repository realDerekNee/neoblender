from types import SimpleNamespace as Stub
import unittest

import numpy as np

from generated_coords import bind_generated, from_rest, request_rest_positions, texture_bounds


class GeneratedCoords(unittest.TestCase):
    def test_manual_texture_space_overrides_bounds_on_undeformed_meshes(self):
        mesh = Stub(use_auto_texspace=False, texspace_location=(1, -2, 0), texspace_size=(2, 4, 1))
        bounds = (np.zeros(3), np.ones(3))
        lo, hi = texture_bounds(mesh, *bounds)
        np.testing.assert_array_equal(lo, [-1, -6, -1])
        np.testing.assert_array_equal(hi, [3, 2, 1])
        self.assertEqual(lo.dtype, np.float32)
        mesh.use_auto_texspace = True
        for source in (mesh, Stub()):
            lo, hi = texture_bounds(source, *bounds)
            self.assertIs(lo, bounds[0])
            self.assertIs(hi, bounds[1])

    def test_normalize_rest_with_original_texture_space(self):
        source = Stub(texspace_location=(3, 6, 9), texspace_size=(2, 0, 3))
        obj = Stub(data=source, add_rest_position_attribute=True)
        points = np.array([[1, 7, 12], [5, 2, 9]], np.float32)

        def copy(name, out):
            self.assertEqual(name, "vector")
            out[:] = points.ravel()

        data = Stub(foreach_get=copy)
        rest = Stub(domain="POINT", data_type="FLOAT_VECTOR", data=data)
        mesh = Stub(attributes={"rest_position": rest}, vertices=[1, 2])
        result = from_rest(obj, mesh, {"needs": ["Generated"]})
        np.testing.assert_array_equal(result, [[0, 0.5, 1], [1, 0.5, 0.5]])
        self.assertIsNone(from_rest(obj, mesh, {"needs": ["Object"]}))
        obj.add_rest_position_attribute = False
        self.assertIsNone(from_rest(obj, mesh, {"needs": ["Generated"]}))

    def test_shared_graph_is_immutable_and_shifted_coordinates_are_distinct(self):
        ops = [["coord", i, [], []] for i in (0, 32, 64, 1, 2)]
        graph = {"ops": ops}
        channels = [("uv", "active")]
        item = dict(node_graph=graph, channels=channels)
        bind_generated(item)
        self.assertEqual([op[1] for op in item["node_graph"]["ops"]], [8, 13, 14, 1, 2])
        self.assertEqual([op[1] for op in graph["ops"]], [0, 32, 64, 1, 2])
        self.assertEqual(len(channels), 1)
        self.assertEqual(len(item["channels"]), 2)
        with self.assertRaises(ValueError):
            bind_generated(dict(node_graph=graph, channels=channels * 8))

    def test_only_deformed_meshes_request_new_attributes(self):
        def mesh(modifier, attrs):
            return Stub(type="MESH", library=None, hide_render=False,
                        data=Stub(shape_keys=None, attributes=attrs), add_rest_position_attribute=False,
                        modifiers=[Stub(show_render=True, type=modifier)])

        items = [mesh("CURVE", {}), mesh("SUBSURF", {}), mesh("LATTICE", {"rest_position": True})]
        request_rest_positions(items)
        self.assertEqual([o.add_rest_position_attribute for o in items], [True, False, False])
