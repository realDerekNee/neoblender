"""The R6 default and the archived R5 product draw cannot share settings."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import paired
from adapter import specialize
from profiles import plan
from scenes import generate


class R6(unittest.TestCase):
    def test_settings(self):
        for key in ("product","control"):
            with self.subTest(key=key):
                old = paired.settings(key,0)
                current = paired.settings(key+"6",0)
                self.assertEqual(old,plan(key,legacy=True)["cycles"])
                self.assertEqual(current,plan(key)["cycles"])
                self.assertEqual(current,dict(old,glossy_bounces=8,sample_clamp_indirect=0,blur_glossy=0))
                self.assertEqual((old["glossy_bounces"],old["blur_glossy"]),(4,1))
        self.assertEqual(paired.flags("metal","product6",0,False),{})
        self.assertEqual(paired.flags("metal","control6",0,False), {"NB_PHYSICS_UNCLAMPED":"1"})
        self.assertEqual(paired.settings("physics",0)["glossy_bounces"],12)

    def test_cannot_mix(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paired,"AUDIT",Path(tmp)):
            root = Path(tmp)
            (root/"old").write_bytes(b"R5")
            (root/"new").write_bytes(b"LEGACY_TRANSPORT")
            for probe,profile in (("old","product6"),("new","product"),("old","control6"),("new","control")):
                d = root/profile
                paired.prepare(d,{"r0":generate(0,20261220,"studio")},profile=profile)
                with self.assertRaisesRegex(ValueError,"transport mismatch"):
                    paired.run(d,[probe],batch=[],profile=profile)

    def test_incomplete_port(self):
        here=paired.ROOT/"crates/neoblender-render/src"
        self.assertEqual(specialize(here),"native-r6")
        with tempfile.TemporaryDirectory() as tmp:
            for f in ("metal_pt.metal","metal_pt.rs","pathtracer.rs"):
                content=(here/f).read_text()
                (Path(tmp)/f).write_text(content.replace("NB_BLUR 0","NB_BLUR 1"))
            with self.assertRaisesRegex(ValueError,"Incomplete R6"):
                specialize(Path(tmp))


if __name__=="__main__":
    unittest.main()
