"""Byte pins for all renderer entry points, not just the instanced executable."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import plan
import reuse_r27
import run


class Reuse(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(reuse_r27.R27,"f02b14e3bd99e0d7b3a633624a431170220c081a")
        self.assertEqual(set(run.PAYLOAD),set(reuse_r27.PINS["binary"]))
        self.assertEqual(reuse_r27.PINS["binary"]["examples/instanced"],
                         "c0ee1b4da7f4c8f5f04ac4b50f8888eff20230badca3c6a196c22a038325f5ec")

    def test_copy_verifies_both_sides_and_never_replaces_a_changed_file(self):
        with TemporaryDirectory() as name:
            old=Path(name)/"trial"
            new=Path(name)/"formal"
            new.mkdir()
            pins={}
            for item in run.PAYLOAD:
                source=old/"target/release"/item
                source.parent.mkdir(exist_ok=True,parents=True)
                source.write_text(item)
                source.chmod(0o755)
                pins[item]=plan.digest(source)
            plan.write(old/"KIT.json",dict(revision=reuse_r27.R27))
            plan.write(old/"target/r27-build.json",dict(revision=reuse_r27.R27,binary=pins))
            with patch.dict(reuse_r27.PINS,{"binary":pins}):
                with self.assertRaisesRegex(ValueError,"never install"):
                    reuse_r27.install(old,old)
                reuse_r27.install(old,new)
                reuse_r27.install(old,new)
                item=new/"target/release/examples/instanced"
                self.assertTrue(os.access(item,os.X_OK))
                item.write_text("edited")
                with self.assertRaisesRegex(ValueError,"binary mismatch"):
                    reuse_r27.install(old,new)
                self.assertEqual(item.read_text(),"edited")
                reuse_r27.verify_files(old/"target/release",run.PAYLOAD)
                (old/"target/release/libnbmesh.dylib").write_text("bad")
                with self.assertRaisesRegex(ValueError,"libnbmesh"):
                    reuse_r27.install(old,new/"second")
                self.assertFalse((new/"second").exists())
