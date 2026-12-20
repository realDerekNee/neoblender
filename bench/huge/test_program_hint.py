"""Exercise the optional pre-evaluation route without a Blender or Metal runtime."""

import argparse
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Data

from precompile import project
from program_hint import materials, publish


class Indices(list):
    def foreach_get(self, key, result):
        assert key == "value"
        result[:] = self


class FakeCompiler:
    def __init__(self, out, images):
        self.channels = []

    def compile(self, _, material):
        if hasattr(material, "missing"):
            self.image_layout(Data(as_pointer=lambda: 42, source="GENERATED"))
        return {"node_graph": {}}


class ProgramHint(unittest.TestCase):
    def setUp(self):
        self.slots = [
            Data(material=Data(name_full=n)) for n in ("mesh", "unused", "fur")
        ]
        self.mesh = Data(
            type="MESH",
            hide_render=False,
            material_slots=self.slots,
            data=Data(
                polygons=[0, 1],
                attributes={"material_index": Data(data=Indices([0, 0]))},
            ),
            particle_systems=[
                Data(settings=Data(type="HAIR", render_type="PATH", material=3))
            ],
        )
        lamp = Data(
            type="LIGHT",
            hide_render=False,
            particle_systems=[],
            visible_diffuse=True,
            visible_glossy=False,
        )
        self.scene = Data(
            objects=[Data(hide_render=True), self.mesh, self.mesh, lamp],
            cycles=Data(max_bounces=3, filter_width=1.5, use_light_tree=False),
            render=Data(resolution_x=2160, resolution_y=1080),
        )

    def test_only_bound_programs_and_emitted_hair(self):
        slots, curves, separate = materials(self.scene)
        self.assertEqual(list(slots), ["fur", "mesh"])
        self.assertTrue(curves and separate)
        with TemporaryDirectory() as directory:
            path = Path(directory)
            self.scene.cycles.use_light_tree = True
            publish(self.scene, FakeCompiler, id, path)
            self.assertEqual(list(path.iterdir()), [path / "programs.json"])
            data = json.loads((path / "programs.json").read_text())
            self.assertFalse(data["inputs"]["separate_channels"])
            self.assertTrue(data["inputs"]["round"])
            self.assertEqual([v["name"] for v in data["programs"]], ["fur", "mesh"])

    def test_unsupported_image_leaves_no_hint(self):
        self.slots[0].material.missing = True
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "packed header"):
                publish(self.scene, FakeCompiler, id, Path(directory))
            self.assertFalse(list(Path(directory).iterdir()))

    def test_precompile_request(self):
        self.assertEqual(
            project("test-1:junk:9"), (Path("target/huge/r4/test-1/junk"), 9)
        )
        for invalid in (
            "../escape:junk:9",
            "test:spring:0",
            "test:junk:4097",
            "test:foo:1",
        ):
            with self.assertRaises(argparse.ArgumentTypeError):
                project(invalid)
