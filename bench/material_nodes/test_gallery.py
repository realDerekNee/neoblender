"""Selection and cached reference checks without running a renderer."""

import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import demo
import gallery


class Gallery(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.blend = self.root / "scene.blend"
        self.blend.write_bytes(b"scene")
        self.lock = self.root / "lock"
        env = patch.dict(os.environ, NB_BENCH_LOCK=str(self.lock), NB_UNTIMED_CPU="1")
        env.start()
        self.addCleanup(env.stop)

    def test_library_does_not_hide_root_or_other_shots(self):
        archive = self.root / "demo.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("assets/lib/props/props.blend", "prop")
            z.writestr("pro/lib/hero/hero.blend", "hero")
            z.writestr("shots/intro.blend", "intro")
            z.writestr("splash.blend", "scene")
            z.writestr("._splash.blend", "ignored")
        with patch("gallery.shutil.disk_usage") as usage:
            usage.return_value.free = 2**40
            paths = gallery.archive(archive, self.root)
        self.assertEqual([p.name for p in paths[:2]], ["splash.blend", "intro.blend"])
        self.assertEqual(len(paths), 4)

    @staticmethod
    def fake_reference(cmd, **kwargs):
        assert "ref" in cmd and cmd[0] == demo.BLENDER
        out = Path(cmd[-3])
        for f in ("cycles42.npy", "cycles83.npy", "reference.json"):
            (out / f).write_bytes(b"reference")
        return subprocess.CompletedProcess(cmd, 0)

    def test_cpu_only_and_single_lease_resume(self):
        with patch("demo.subprocess.run", side_effect=self.fake_reference) as ref:
            demo.run("scene", self.blend, self.root, 80, 16, references_only=True)
            demo.run("scene", self.blend, self.root, 80, 16, references_only=True)
            self.assertEqual(ref.call_count, 1)
            (self.root / "scene/cycles83.npy").unlink()
            demo.run("scene", self.blend, self.root, 80, 16, references_only=True)
            self.assertEqual(ref.call_count, 2)
        with patch("demo.subprocess.run", return_value=subprocess.CompletedProcess([], 0, "")) as lease:
            demo.run("scene", self.blend, self.root, 80, 16)
            lease.assert_called_once()
            command = lease.call_args.args[0]
            self.assertEqual(command[0], demo.HERE / "lock.sh")
            self.assertEqual(command[-2:], ["--leased", demo.render.BINARY])

    def test_stale_input_or_unowned_lock_fails_closed(self):
        with patch("demo.subprocess.run", side_effect=self.fake_reference):
            demo.run("scene", self.blend, self.root, 80, 16, references_only=True)
        manifest = json.loads((self.root / "scene/source.json").read_text())
        self.assertEqual(manifest["spp"], 16)
        with self.assertRaisesRegex(RuntimeError, "missing GPU lease"):
            demo.run("scene", self.blend, self.root, 80, 16, require_lease=True)
        self.lock.write_text(str(os.getppid()))
        with self.assertRaisesRegex(RuntimeError, "changed"):
            demo.run("scene", self.blend, self.root, 80, 32, require_lease=True)
        self.blend.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "changed"):
            demo.run("scene", self.blend, self.root, 80, 16, require_lease=True)
