import hashlib
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import unittest

from launch import check_pack, launch_args


class ColdLaunch(unittest.TestCase):
    def test_forced_and_packaged_are_the_same_render_schedule(self):
        for name in ("classroom", "monster"):
            forced = launch_args(name, "compile", "dest", "one", None)
            shipped = launch_args(name, "shipped", "dest", "one", "/pack")
            self.assertIn("--uncached-shaders", forced)
            self.assertNotIn("--pipeline-pack", forced)
            self.assertIn("--pipeline-pack", shipped)
            self.assertNotIn("--uncached-shaders", shipped)
            self.assertEqual([x for x in forced if x != "--uncached-shaders"],
                             [x for x in shipped if x not in ("--pipeline-pack", "/pack")])
            if name == "monster":
                self.assertNotIn("--group-bands", forced)
                self.assertIn("--bounded-bands", forced)
                self.assertNotIn("--fine-bands", forced)
                self.assertEqual(forced[forced.index("--spp")+1], "13")
                hosts = launch_args(name, "hosts", "dest", "first", "/pack")
                self.assertEqual(hosts[hosts.index("--spp")+1], "13")
                self.assertIn("--residual", hosts)

    def test_only_disposable_classroom_hosts_lower_refine_priority(self):
        args = launch_args("classroom", "hosts", "dest", "first", "/pack")
        self.assertIn("--background-refine", args)
        self.assertIn("--stack-preview", args)
        self.assertEqual(args[args.index("--chart-workers")+1], "4")
        self.assertNotIn("--parallel-bands", args)
        self.assertNotIn("--fine-bands", args)
        self.assertIn("--bounded-bands", args)
        self.assertNotIn("--background-refine", launch_args("classroom", "hosts", "dest", "first", "/pack", defer=True))
        for name, tier in [("monster", "hosts"), ("classroom", "shipped"), ("classroom", "compile")]:
            self.assertNotIn("--background-refine", launch_args(name, tier, "dest", "one", "/pack"))

    def test_cycles_no_neo_options(self):
        base = ["classroom", "cycles", "dest", "--tag", "cycles", "--spp", "4", "--height", "360"]
        for tier in ("cycles", "cycles-stock"):
            self.assertEqual(launch_args("classroom", tier, "dest", "cycles", None), base)

    def test_pack_integrity(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            manifest = dict(still_only=True, os=platform.mac_ver()[0], arch=platform.machine(), files={})
            for i in (0, 1):
                name = f"render-{i:032x}.metallib"
                blob = bytes([i])
                (p / name).write_bytes(blob)
                manifest["files"][name] = dict(bytes=1, sha256=hashlib.sha256(blob).hexdigest())
            (p / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(check_pack(p), manifest)
            (p / name).write_bytes(b"x")
            with self.assertRaises(ValueError):
                check_pack(p)
            manifest["files"]["../other"] = manifest["files"].pop(name)
            (p / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                check_pack(p)


class ConcurrentGrids(unittest.TestCase):
    def test_concurrent_grids_only_for_fine_classroom(self):
        from unittest.mock import patch
        from types import SimpleNamespace
        from resident import driver
        import os
        flags = dict(mode="fast", bounded_bands=False, scene="classroom", height=360, spp=12, stream_mesh=True,
                     fine_bands=True, group_bands=True, parallel_bands="8x8",
                     still_only=True, shader_cache=None, pipeline_pack=None, short_pacing=True)
        with patch.dict(os.environ, {}):
            for overrides in (dict(scene="monster"), dict(height=180), dict(spp=13),
                              dict(uncached_shaders=True), dict(fine_bands=False),
                              dict(group_bands=False), dict(stream_mesh=False)):
                with self.assertRaises(ValueError):
                    driver.setup(SimpleNamespace(**{**flags, **overrides}))
            with self.assertRaisesRegex(ValueError, "ErrorHang"):
                driver.setup(SimpleNamespace(**{**flags, "parallel_bands": "16x8"}))
            driver.setup(SimpleNamespace(**flags))
            self.assertEqual(os.environ["NB_FIRST_FRAME_PARALLEL_BANDS"], "8x8")
            driver.setup(SimpleNamespace(**{**flags, "parallel_bands": None}))
            self.assertNotIn("NB_FIRST_FRAME_PARALLEL_BANDS", os.environ)
