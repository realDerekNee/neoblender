"""Graph compilation invariants independent of Blender."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from node_graph import Compiler, Unsupported, corner_uv, generated_bounds, island_roots, strand_offsets


class TestNodeGraph(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path("target"))
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.graph = Compiler(self.out, {})

    def test_missing_external_image_keeps_color_and_alpha_in_the_graph(self):
        n = SimpleNamespace(image=SimpleNamespace(source="FILE", size=(0, 0), has_data=False,
                                                  name="external.jpg"))
        c = self.graph
        self.assertEqual(c.image(n, c.zero, False), c.literal((1, 0, 1, 1)))
        self.assertEqual(c.image(n, c.zero, True), c.one)
        self.assertEqual(c.issues, ["missing Image Texture external.jpg"])
        self.assertFalse(c.images)
        n.image.source = "GENERATED"
        n.image.colorspace_settings = SimpleNamespace(name="Raw")
        with self.assertRaises(Unsupported):
            c.image(n, c.zero, False)

    def test_bump_resolves_zero_xyz_from_group_vector_without_losing_linked_normals(self):
        c = self.graph
        group_zero = c.literal((0, 0, 0))
        self.assertNotEqual(group_zero, c.zero)
        self.assertEqual(c.bump_base(group_zero), c.coord("Normal"))
        self.assertEqual(c.bump_base(c.zero), c.coord("Normal"))
        self.assertEqual(c.bump_base(c.literal((0, 0, 0, 0.5))), c.coord("Normal"))
        self.assertEqual(c.bump_base(group_zero, 1), c.coord("Normal", 1))
        for src in [c.literal((0, 0, 1)), c.literal((-1, 0, 0)), c.coord("TrueNormal")]:
            self.assertEqual(c.bump_base(src), src)

    def test_generated_plane_uses_pre_displacement_height(self):
        plane = np.array([[-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        displaced = plane.copy()
        displaced[:, 2] = [-.1, .1, .03]
        src = SimpleNamespace(vertices=plane, use_auto_texspace=True, texco_mesh=None, shape_keys=None)
        sub = SimpleNamespace(type="SUBSURF", show_render=True)
        move = SimpleNamespace(type="DISPLACE", show_render=True, direction="NORMAL", space="LOCAL")
        obj = SimpleNamespace(type="MESH", modifiers=[sub, move], original=SimpleNamespace(data=src))
        def bounds():
            return generated_bounds(obj, displaced, lambda v, attr, dim: v)
        np.testing.assert_allclose(bounds(), [plane.min(0), plane.max(0)])
        for move.direction in ("RGB_TO_XYZ", "X"):
            np.testing.assert_allclose(bounds(), [displaced.min(0), displaced.max(0)])
        move.direction = "Z"
        np.testing.assert_allclose(bounds(), [plane.min(0), plane.max(0)])
        src.vertices = displaced
        np.testing.assert_allclose(bounds(), [displaced.min(0), displaced.max(0)])
        src.vertices = plane
        obj.modifiers.append(SimpleNamespace(type="NODES", show_render=True))
        np.testing.assert_allclose(bounds(), [displaced.min(0), displaced.max(0)])

    def test_pointiness_can_share_rgb_without_aliasing_attribute_factor(self):
        geo = SimpleNamespace(mute=False, type="NEW_GEOMETRY")
        attr = SimpleNamespace(
            mute=False, type="ATTRIBUTE", attribute_type="GEOMETRY", attribute_name="dirt"
        )
        for order in (False, True):
            c = Compiler(self.out, {})
            sockets = [SimpleNamespace(node=geo, name="Pointiness"), SimpleNamespace(node=attr, name="Fac")]
            indices = {o.name: c.output(o, 0) for o in (sockets[::-1] if order else sockets)}
            self.assertTrue(c.lower_pointiness())
            self.assertEqual(c.attribute, "dirt")
            self.assertEqual(c.ops[indices["Pointiness"]][:2], ["attribute", 3])
            self.assertEqual(c.ops[indices["Fac"]][:2], ["attribute", 2])

    def test_pointiness_keeps_its_own_stream_or_rejects_an_occupied_alpha(self):
        self.graph.emit("pointiness")
        self.assertFalse(self.graph.lower_pointiness())
        self.assertEqual(self.graph.attribute, "__POINTINESS__")
        self.assertEqual(self.graph.ops[-1][:2], ["attribute", 2])
        c = Compiler(self.out, {})
        c.attribute = "Col"
        c.emit("attribute", mode=3)
        c.emit("pointiness")
        with self.assertRaisesRegex(Unsupported, "no spare attribute channel"):
            c.lower_pointiness()

    def test_fallback_releases_only_images_added_by_that_graph(self):
        registry = {(3, True): (0, 256, "image8")}
        (self.out / "node0.rgba").write_bytes(b"shared")
        compiler = Compiler(self.out, registry)

        def rejected(n, mat):
            for i in (1, 2):
                (self.out / f"node{i}.rgba").write_bytes(b"new")
                registry[(i + 3, True)] = i, 256, "image8"
            raise Unsupported("missing UV")

        with patch.object(compiler, "_compile", rejected), self.assertRaisesRegex(Unsupported, "missing UV"):
            compiler.compile(None, None)
        self.assertEqual(registry, {(3, True): (0, 256, "image8")})
        self.assertEqual(list(self.out.iterdir()), [self.out / "node0.rgba"])
        self.assertEqual((self.out / "node0.rgba").read_bytes(), b"shared")

    def test_muted_mix_uses_the_internal_link_for_the_requested_output(self):
        node = SimpleNamespace(mute=True)
        result = SimpleNamespace(node=node, type="RGBA")
        color = SimpleNamespace(type="RGBA", is_linked=False, default_value=[0.25, 0.5, 0.75, 1])
        node.internal_links = [SimpleNamespace(from_socket=color, to_socket=result)]
        self.assertEqual(self.graph.output(result, 0), self.graph.literal(color.default_value))
        color.type = "VALUE"
        with self.assertRaises(Unsupported):
            self.graph.output(result, 0)
        node.internal_links = []
        with self.assertRaises(Unsupported):
            self.graph.output(result, 0)

    def test_unassigned_image_is_opaque_magenta_without_atlas_storage(self):
        node = SimpleNamespace(image=None)
        rgb = self.graph.image(node, self.graph.zero, 0)
        alpha = self.graph.image(node, self.graph.zero, 1)
        self.assertEqual(tuple(self.graph.ops[rgb][3][0]), (1, 0, 1, 1))
        self.assertEqual(alpha, self.graph.one)
        self.assertEqual(self.graph.issues, ["unassigned Image Texture"])
        self.assertFalse(self.graph.images)

    @patch.dict("os.environ", NB_PACK_IMAGES="1")
    def test_compact_textures_require_identical_channels_and_opaque_alpha(self):
        for i, (op, channels, pixel) in enumerate([
            ("gray8", 1, [31, 31, 31, 255]),
            ("rgb8", 3, [31, 32, 31, 255]),
            ("image8", 4, [31, 31, 31, 254]),
        ]):
            data = np.tile(np.array(pixel, dtype=np.uint8), (17, 1))
            data[-1] = [9, 9, 9, 255]
            im = SimpleNamespace(
                source="FILE", size=(17, 1), as_pointer=lambda: i,
                colorspace_settings=SimpleNamespace(name="Non-Color"), is_float=False,
                alpha_mode="STRAIGHT",
                pixels=SimpleNamespace(foreach_get=lambda buf: np.copyto(buf, data.flatten() / 255)),
            )
            node = SimpleNamespace(
                image=im, extension="CLIP", interpolation="Linear", projection="FLAT",
                projection_blend=0, outputs={"Alpha": SimpleNamespace(is_linked=True)},
            )
            for alpha in (0, 1):
                compiler = Compiler(self.out, self.graph.images)
                idx = compiler.image(node, compiler.zero, alpha)
                self.assertEqual(compiler.ops[idx][:2], [op, 3 + 16 * alpha])
            stored = (self.out / f"node{i}.rgba").read_bytes()
            expected = data[:, :channels].tobytes()
            self.assertEqual(stored, expected + bytes(-len(expected) % 16))
        self.assertEqual(len(self.graph.images), 3)

    @patch.dict("os.environ", NB_PACK_IMAGES="1")
    def test_non_power_of_two_image_uses_integer_texel_indices(self):
        im = SimpleNamespace(
            source="FILE", size=(4097, 4097), as_pointer=lambda: 12,
            colorspace_settings=SimpleNamespace(name="sRGB"), is_float=False,
            alpha_mode="STRAIGHT",
        )
        node = SimpleNamespace(
            image=im, extension="REPEAT", interpolation="Linear", projection="FLAT",
            projection_blend=0, outputs={"Alpha": SimpleNamespace(is_linked=False)},
        )
        # Simulate a previously loaded image without allocating its pixel buffer.
        self.graph.images[(12, True)] = 3, ((4097**2 + 1023) // 1024) * 256, "image8"
        reg = self.graph.image(node, self.graph.zero, 0)
        self.assertEqual(self.graph.ops[reg][3][0], [3, 4097, 4097, 0])
        for size in [(0, 1), (1, 65537), (8193, 8192)]:
            im.size = size
            with self.assertRaises(Unsupported):
                self.graph.image(node, self.graph.zero, 0)

    def test_packed_image_resolves_metadata_lazily(self):
        class PackedImage:
            source = "FILE"
            colorspace_settings = SimpleNamespace(name="")
            alpha_mode = "STRAIGHT"
            is_float = False
            pixels = SimpleNamespace(foreach_get=lambda dst: dst.fill(0.5))

            def as_pointer(self):
                return 23

            @property
            def size(self):
                self.colorspace_settings.name = "sRGB"
                return 1, 1

        node = SimpleNamespace(
            image=PackedImage(),
            extension="REPEAT",
            interpolation="Linear",
            projection="FLAT",
            projection_blend=0,
            outputs={"Alpha": SimpleNamespace(is_linked=False)},
        )
        reg = self.graph.image(node, self.graph.coord("UV"), 0)
        self.assertEqual(self.graph.ops[reg][1], 64)

    def test_ordered_islands_keep_actual_root_and_separate_coincident_vertices(self):
        edges = np.array([[3, 1], [0, 2], [1, 2], [4, 5], [2, 0]], dtype=np.int32)
        np.testing.assert_array_equal(island_roots(7, edges), [3, 3, 3, 3, 4, 4, 6])
        np.testing.assert_array_equal(island_roots(3, []), [0, 1, 2])

    def test_particle_id_does_not_alias_object_id(self):
        for name, mode in [
            ("Random", 15),
            ("ObjectNormal", 16),
            ("ParticleRandom", 17),
            ("ParticleIndex", 18),
        ]:
            self.assertEqual(self.graph.ops[self.graph.coord(name)][1], mode)

    def test_cse_and_shifted_inputs(self):
        a = self.graph.coord("UV")
        self.assertEqual(a, self.graph.coord("UV"))
        self.assertNotEqual(a, self.graph.coord("UV", 1))
        self.assertNotEqual(a, self.graph.coord("UV", 2))
        self.assertEqual(self.graph.needs, {"UV"})
        self.assertEqual(self.graph.literal([1, 1, 1, 1]), self.graph.one)

    def test_evaluated_uv_corner_count(self):
        def read(coll, name, width):
            return name, len(coll), width

        layer = SimpleNamespace(uv=[0, 1, 2], data=[])
        self.assertEqual(corner_uv(layer, 3, read), ("vector", 3, 2))
        self.assertIsNone(corner_uv(layer, 4, read))
        self.assertIsNone(corner_uv(None, 3, read))
        self.assertEqual(corner_uv(SimpleNamespace(data=[0, 1, 2]), 3, read), ("uv", 3, 2))

    def test_evaluated_curve_sentinel_and_offsets(self):
        hair = SimpleNamespace(name="comb", curves=[], points=[], curve_offset_data=[0])
        self.assertIsNone(strand_offsets(hair, self.fail))
        hair.curves = range(2)
        hair.points = range(6)
        with self.assertRaisesRegex(ValueError, "curve count"):
            strand_offsets(hair, self.fail)

        def read(collection, field, width, dtype):
            self.assertEqual((field, width), ("value", 1))
            return np.array(collection, dtype=dtype).reshape(-1, width)

        hair.curve_offset_data = [0, 3, 6]
        np.testing.assert_array_equal(strand_offsets(hair, read), [0, 3, 6])
        hair.curve_offset_data = [0, 3, 7]
        with self.assertRaisesRegex(ValueError, "curve offsets"):
            strand_offsets(hair, read)

    def test_operation_limit_is_separate_from_the_live_register_limit(self):
        for i in range(2, 512):
            self.graph.literal(i)
        self.assertEqual(self.graph.literal(42), 42)
        self.graph.check_pressure()
        with self.assertRaisesRegex(Unsupported, "512 node operations"):
            self.graph.literal(512)

    def test_leaf_and_query_inputs_stay_live_until_after_the_last_op(self):
        for i in range(2, 64):
            self.graph.literal(i)
        self.graph.emit("occlusion", [61, 62, 63])
        self.graph.leaves = [[0, 0, list(range(i, i + 20))] for i in (1, 21, 41)]
        with self.assertRaisesRegex(Unsupported, "64 live registers"):
            self.graph.check_pressure()
        self.graph.leaves.pop()
        self.graph.check_pressure()

    @patch.dict("os.environ", NB_PACK_IMAGES="0")
    def test_byte_image_shared_across_programs(self):
        def pixels(a):
            a[:] = [1, 0.25, 0, 0.5]

        im = SimpleNamespace(
            source="FILE",
            colorspace_settings=SimpleNamespace(name="sRGB"),
            size=(1, 1),
            as_pointer=lambda: 12,
            pixels=SimpleNamespace(foreach_get=pixels),
            alpha_mode="STRAIGHT",
            is_float=False,
        )
        node = SimpleNamespace(
            image=im,
            extension="REPEAT",
            interpolation="Linear",
            projection="FLAT",
            projection_blend=0,
            outputs={"Alpha": SimpleNamespace(is_linked=True)},
        )
        shared = Compiler(self.out, self.graph.images)
        for graph, alpha in [(self.graph, 0), (shared, 1)]:
            i = graph.image(node, graph.coord("UV"), alpha)
            op = graph.ops[i]
            self.assertEqual(op[1], 96 + 16 * alpha)
            self.assertEqual(op[3][0], [0, 1, 1, 0])
        self.assertEqual(len(self.graph.images), 1)
        np.testing.assert_allclose(
            np.fromfile(self.out / "node0.rgba", "<f4"), [128 / 255, 32 / 255, 0, 0.5]
        )
        with patch.dict("os.environ", NB_PACK_IMAGES="1"):
            packed = Compiler(self.out, {})
            op = packed.ops[packed.image(node, packed.coord("UV"), 0)]
            self.assertEqual(op[0], "image8")
            buf = np.fromfile(self.out / "node0.rgba", np.uint8)
            self.assertEqual(len(buf), 16)
            np.testing.assert_array_equal(buf[:4], [128, 32, 0, 128])
            self.assertFalse(buf[4:].any())
        im.source = "TILED"
        with self.assertRaises(Unsupported):
            self.graph.image(node, self.graph.zero, 0)
