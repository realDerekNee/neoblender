"""The same linked asset can be placed in collections with incompatible camera masks."""

import io
import struct
import unittest
from types import SimpleNamespace as Obj

import numpy as np
from layer_capture import Instances, LayerCapture
from layer_cutouts import sided_group


def base(index, hidden=False, matte=False):
    return Obj(
        as_pointer=lambda: index,
        original=Obj(
            as_pointer=lambda: index,
            name=f"object{index}",
            is_holdout=False,
            is_shadow_catcher=False,
            parent=None,
            pass_index=0,
            holdout_get=lambda view_layer: matte,
            indirect_only_get=lambda view_layer: hidden,
        ),
        data=Obj(as_pointer=lambda: index),
        visible_camera=True,
        visible_diffuse=True,
    )


class Transform:
    def to_3x3(self):
        return Obj(determinant=lambda: 1)

    def inverted_safe(self):
        return np.eye(4)

    def __matmul__(self, other):
        return other


class LayerVisibility(unittest.TestCase):
    def test_instancer_holdout_and_indirect_do_not_leak(self):
        layer = Obj(
            name="Foreground",
            use_pass_cryptomatte_object=False,
            use_pass_cryptomatte_material=False,
            use_pass_cryptomatte_asset=False,
            use_pass_ambient_occlusion=False,
            pass_alpha_threshold=.5,
            cycles=Obj(use_pass_shadow_catcher=False),
        )
        scene = Obj(render=Obj(film_transparent=True), cycles=Obj(volume_bounces=0, transparent_max_bounces=128))
        capture = LayerCapture(scene, layer, {}, None)
        self.assertEqual(capture.result["transparent_bounces"], 128)
        for parent in (base(3, True), base(4, matte=True), None, base(3, True)):
            capture.instancer(parent)
            capture.block(base(1), None, None)
        self.assertEqual([b["flags"] for b in capture.metadata], [2, 1, 0, 2])
        self.assertEqual(len(capture.instancers), 2)

    def test_instance_spans_separate_indirect_geometry(self):
        result = dict(blocks=[], triangles=6)
        pool = Instances(result, io.BytesIO())
        obj = base(1)
        for flags in (0, 2):
            self.assertFalse(pool.repeated(obj, Transform(), flags))
            result["blocks"].append(("leaf", 3))
            pool.finish_base(obj, flags)
        for flags in (2, 0, 2):
            self.assertTrue(pool.repeated(obj, Transform(), flags))
        pool.finish()
        self.assertEqual(result["instance_assets"], [[1, 2], [0, 1]])
        self.assertEqual(result["expanded_triangles"], 15)
        self.assertEqual(result["extra_instances"], 3)

    def test_object_info_carries_exact_evaluated_origin(self):
        spec = dict(blocks=[], triangles=1)
        stream = io.BytesIO()
        pool = Instances(spec, stream, exact_inputs=True)
        obj = base(1)
        self.assertFalse(pool.repeated(obj, Transform(), 0))
        spec["blocks"].append(("leaf", 1))
        pool.finish_base(obj, 0)
        transform = Transform()
        transform.translation = [np.float32(.01), np.float32(-.12345), np.float32(1.00000025)]
        self.assertTrue(pool.repeated(obj, transform, 0, Obj(random_id=-1)))
        self.assertTrue(spec["instance_info"])
        self.assertEqual(len(stream.getvalue()), 68)
        self.assertEqual(stream.getvalue()[52:], struct.pack("<4f", *transform.translation, 1.))

    def test_backfacing_and_uv_required_for_sided_recovery(self):
        def socket(node, name="Output"):
            return Obj(type="RGBA", is_linked=True, links=[Obj(from_node=node, from_socket=Obj(name=name))])

        uv = Obj(type="UVMAP", uv_map="", from_instancer=False)
        field = Obj(type="GROUP", inputs={"Vector": socket(Obj(type="REROUTE", inputs=[socket(uv)]))})
        tint = socket(field)
        group = Obj(type="GROUP", inputs={"Diffuse Color": tint})
        factor = socket(Obj(type="NEW_GEOMETRY"), "Backfacing")
        mix = Obj(
            type="MIX_SHADER", mute=False, inputs=[factor, socket(group), socket(Obj(type="BSDF_TRANSPARENT"))]
        )
        self.assertEqual(sided_group(mix), (tint, None, ""))
        factor.links[0].from_socket.name = "Pointiness"
        self.assertIsNone(sided_group(mix))
        factor.links[0].from_socket.name = "Backfacing"
        uv.from_instancer = True
        self.assertIsNone(sided_group(mix))
