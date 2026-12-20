"""Conservative graph eligibility. No Blender or GPU needed."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from constant_mask import invariant
from export_cache import AtlasWriter
from material_pool import WorkerAtlas


class Sockets(dict):
    def __iter__(self):
        return iter(self.values())


def socket(name, source=None, value=False):
    links = [] if source is None else [NS(from_node=source)]
    return NS(name=name, links=links, is_linked=bool(links), default_value=value)


class ConstantMask(unittest.TestCase):
    def setUp(self):
        self.mask = NS(
            bl_idname="CompositorNodeEllipseMask",
            mute=False,
            inputs=Sockets(Value=socket("Value")),
        )
        self.size = NS(
            bl_idname="CompositorNodeRelativeToPixel",
            mute=False,
            inputs=Sockets(Image=socket("Image", self.mask), Value=socket("Value")),
        )
        self.blur = NS(
            bl_idname="CompositorNodeBlur",
            mute=False,
            inputs=Sockets(
                Image=socket("Image", self.mask), Size=socket("Size", self.size)
            ),
            outputs={"Image": NS(is_linked=True)},
        )
        self.blur.inputs["Extend Bounds"] = socket("Extend Bounds")

    def test_only_closed_mask(self):
        self.assertTrue(invariant(self.blur))
        self.mask.inputs["Value"] = socket("Value", NS())
        self.assertFalse(invariant(self.blur))

    def test_relative_to_another_image_is_dynamic(self):
        self.size.inputs["Image"] = socket("Image", NS())
        self.assertFalse(invariant(self.blur))

    def test_no_linked_size_or_mute(self):
        self.size.inputs["Value"] = socket("Value", NS())
        self.assertFalse(invariant(self.blur))
        self.size.inputs["Value"] = socket("Value")
        self.mask.mute = True
        self.assertFalse(invariant(self.blur))

    def test_no_variable_domain(self):
        self.blur.inputs["Extend Bounds"].default_value = True
        self.assertFalse(invariant(self.blur))


class BackgroundBuffers(unittest.TestCase):
    def test_rna_is_copied_and_ready_waits_for_write(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            atlas = WorkerAtlas(path, "1", 1)
            values = np.arange(16, dtype=np.float32) / 16
            im = NS(
                as_pointer=lambda: 1,
                source="GENERATED",
                size=(2, 2),
                alpha_mode="STRAIGHT",
                is_float=True,
                pixels=NS(foreach_get=lambda a: np.copyto(a, values)),
            )
            atlas.layout(im)
            expected = values.tobytes()
            atlas.store(im, "Raw", 2, 2, False, 4, 0)
            self.assertEqual(len(atlas.tasks), 1)
            values[:] = 0
            AtlasWriter.finish(atlas)
            self.assertEqual((path / "node0.rgba").read_bytes(), expected)

    def test_io_failure_prevents_publication(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            atlas = WorkerAtlas(path, "1", 1)
            im = NS(
                as_pointer=lambda: 1,
                source="GENERATED",
                size=(2, 2),
                alpha_mode="STRAIGHT",
                is_float=True,
                pixels=NS(foreach_get=lambda a: a.fill(1)),
            )
            atlas.layout(im)
            with patch("export_cache.write_array", side_effect=OSError("full")):
                atlas.store(im, "Raw", 2, 2, False, 4, 0)
                with self.assertRaisesRegex(OSError, "full"):
                    AtlasWriter.finish(atlas)
            self.assertFalse((path / "images.json").exists())
