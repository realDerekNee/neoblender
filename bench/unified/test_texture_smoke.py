"""Offline texture diagnostic tests. No Blender, Metal or real project."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import texture_smoke as smoke


class TextureSmoke(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)
        self.scene = self.path/"snapshot"
        self.scene.mkdir()
        (self.scene/"inputs").write_text("fixed")
        self.calls = []
        self.ms = 31
        self.switched = True

    def call(self, mode, args, env):
        enabled = "NB_INSTANCED_TEXTURES" not in env
        self.calls.append((mode, args[2:], env.get("NB_INSTANCED_TEXTURES")))
        self.assertNotIn("HB_INSTANCED_TEXTURES", env)
        self.assertEqual(env["NB_STILL_EXACT_GUIDES"], "0")
        (self.scene/(mode+"-0.film")).write_bytes(b"mock")
        return "RESULT "+json.dumps(dict(node_textures=2 if enabled and self.switched else 0,
            ms=[1000], device="Apple test", metal_rt=True, width=640, height=384, seed=607, spp=8,
            metal_commands=dict(valid=True, count=3, max_ms=self.ms)))

    def test_one_frame_per_mode(self):
        with patch.dict("os.environ", NB_INSTANCED_TEXTURES="0", HB_INSTANCED_TEXTURES="0"):
            smoke.capture(self, self.scene, "mock")
        self.assertEqual(self.calls, [("on", ["8", "607", "1", "on"], None),
                                      ("off", ["8", "607", "1", "off"], "0")])

    def test_exactly_100_ms_stops_before_second_render(self):
        self.ms = 100
        with self.assertRaisesRegex(ValueError, "Metal command"):
            smoke.capture(self, self.scene, "mock")
        self.assertEqual(len(self.calls), 1)

    def test_missing_hardware_path_fails(self):
        self.switched = False
        with self.assertRaisesRegex(ValueError, "texture path"):
            smoke.capture(self, self.scene, "mock")

    def test_unscaled_ordered_crops_and_tangent_orientation(self):
        ramp = np.zeros((384,640,3,4), dtype="<f4")
        ramp[:,:,0,:3] = np.linspace(4,1,640)[None,:,None]
        ramp[0,:,0,:3] = 8
        f = self.path/"raw"
        ramp.tofile(f)
        left = smoke.pixels(f)
        self.assertTrue((left[0]==255).all())
        self.assertTrue((left[-1]<255).all())
        right = left.copy()
        right[90:120,64:90] = 0
        smoke.compare(dict(on=left, off=right), self.path)
        for label, x in [("plane",24), ("sphere",334)]:
            with Image.open(self.path/(label+"-100.png")) as im:
                self.assertEqual(im.size, (560,280))
                data = np.array(im)
            np.testing.assert_array_equal(data[:,:280], left[52:332,x:x+280])
            np.testing.assert_array_equal(data[:,280:], right[52:332,x:x+280])
        with self.assertRaisesRegex(ValueError, "green response"):
            smoke.compare(dict(on=left[:,::-1], off=right), self.path)
