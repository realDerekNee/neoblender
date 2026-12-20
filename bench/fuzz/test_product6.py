"""The R6 default and the archived R5 product draw cannot share settings."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import paired
import review6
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

    def test_report_rejects_incomplete_retry(self):
        scene = dict(generate(0,20261220,"studio"),spp=64)
        passed = dict(passed=True,spatial_passed=True)
        fail = dict(neo=0.,cycles=0.,invalid="black",passed=False,spatial_passed=False)
        low = {"r0":(scene,fail), "r1":(dict(scene,index=1),passed)}
        high = {"r0":(dict(scene,spp=1024),passed)}
        versions = {("example","hash")}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), \
                patch.object(review6,"validate_control",return_value=Counter()), \
                patch.object(review6,"frozen"), patch.object(review6,"load_panel") as load:
            root = Path(tmp)
            load.side_effect = [({},None),(low,versions),({},versions)]
            with self.assertRaises(ValueError):
                review6.main(root,root,root,"probe")
            self.assertFalse((root/"REPORT.md").exists())
            load.side_effect = [({},None),(low,versions),(high,versions)]
            review6.main(root,root,root,"probe")
            self.assertIn("2/2", (root/"REPORT.md").read_text())
            self.assertEqual(len((root/"product.csv").read_text().splitlines()),3)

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
