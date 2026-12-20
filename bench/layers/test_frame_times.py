import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from frame_times import PLANES, native_layer
from film import read_exr, write_exr
import run


class FrameTimes(unittest.TestCase):
    def test_nonoverlap_and_legacy_unknowns(self):
        sample = ("nb: prepared scene 110 ms\nhb: metal init 1 ms\nhb: upload 20 ms\n"
                  "hb: instance AS 7 ms\nhb: gpu kernel 200 ms (2 command buffers, 1 spp each)\n"
                  "hb: gpu render 300 ms\nhb: readback 2 ms\n")
        row, planes = native_layer(sample, .6, None)
        self.assertFalse(planes)
        self.assertAlmostEqual(row["gpu_render_minus_kernel"], .1)
        self.assertIsNone(row["trace_wall"])
        full = sample + "hb: pipeline 54 ms\nhb: fused trace 215 ms\nNB_LAYER_SECONDS " + json.dumps(
            dict(layer_inputs=.005, film_write=.02, plane_seconds=[.0001]*len(PLANES)))
        row, _ = native_layer(full, .6, .01)
        self.assertAlmostEqual(row["other"], .163)
        with self.assertRaises(ValueError):
            native_layer(full, .31, .01)
        with self.assertRaises(ValueError):
            native_layer(full + "\n" + full, .6, .01)

    def test_project_switches_can_not_inherit_overrides(self):
        with tempfile.TemporaryDirectory() as tmp, patch("run.dispatch_film") as launch, patch.dict(
                run.os.environ, {"NB_PHYSICS_UNCLAMPED":"1", "NB_FILTER_GLOSSY":"1", "NB_LEGACY_TRANSPORT":"1"}):
            folder = Path(tmp)
            for clamp, blur in ((10.,1.), (0.,0.), (0.,1.), (1.,0.)):
                spec = dict(height=480, tiles=0, layer_blocks=[], materials={}, bounces=4,
                            limits=dict(clamp=[0.,clamp], blur=blur, bounces=[5,5,12]))
                (folder/"scene.json").write_text(json.dumps(spec))
                run.render(folder, 16, 83)
                env = launch.call_args.args[-1]
                self.assertNotIn("NB_PHYSICS_UNCLAMPED", env)
                self.assertNotIn("NB_LEGACY_TRANSPORT", env)
                self.assertEqual("NB_FILTER_GLOSSY" in env, bool(blur))
                self.assertEqual("NB_CLAMP_INDIRECT" in env, bool(clamp))
                self.assertEqual(launch.call_args.args[0], spec)

    def test_channel_times_do_not_change_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output.exr"
            x = {"A.Combined": np.arange(24, dtype=np.float32).reshape(2,3,4),
                 "B.Depth": np.ones((2,3,1), np.float32)}
            clocks = write_exr(path, x)
            self.assertEqual(set(x), set(clocks["pack_passes"]))
            self.assertAlmostEqual(sum(clocks["pack_passes"].values()), clocks["pack_exr"])
            for k, data in read_exr(path).items():
                np.testing.assert_array_equal(data, x[k])
