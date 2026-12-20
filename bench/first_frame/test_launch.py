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
                self.assertEqual(forced[forced.index("--spp")+1], "11")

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
