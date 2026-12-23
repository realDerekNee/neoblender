"""Exercise DSL validation, the bridge inputs, and image regressions using only renderer outputs."""

import hashlib
import json
from pathlib import Path
import subprocess
import unittest

from score import metrics, pixels, root


class Volumes(unittest.TestCase):
    def parse(self, name, env):
        src = root / (name + ".nb")
        root.mkdir(parents=True, exist_ok=True)
        src.write_text(env + "\n")
        return subprocess.run(["target/release/examples/volume_ir", src], capture_output=True, text=True)

    def test_defaults_and_input(self):
        old = self.parse("old", 'env("dark_studio",fog=0.2)')
        self.assertNotIn("fog_box", json.loads(old.stdout)["environment"])
        for arg in ("fog_size=(1,0,3)", "fog_size=2,smoke_scale=-1", "smoke_scale=2", "fog_center=(1,2,3)"):
            bad = self.parse("bad", f'env("dark_studio",fog=0.1,{arg})')
            self.assertIn("local fog", bad.stderr)
            self.assertNotEqual(bad.returncode, 0)
        valid = self.parse(
            "valid", 'env("solid",fog=0.2,fog_size=(1,2,3),fog_center=(2,3,4),smoke_scale=4,smoke_phase=5)'
        )
        box = json.loads(valid.stdout)["environment"]["fog_box"]
        self.assertEqual(box, dict(size=[1, 2, 3], center=[2, 3, 4], smoke_scale=4, phase=5))

    def test_repeated_cycles_frames_are_distinct(self):
        for name in ["beam", "haze", "liquid", "smoke"]:
            for tag in ["cy0", "cy1"]:
                imgs = [root / tag / f"{name}_{s}spp.png" for s in [4, 16, 64]]
                self.assertEqual(len({hashlib.sha256(p.read_bytes()).digest() for p in imgs}), 3)

    def test_single_spot(self):
        ref = pixels(root / "cyhi/beam_4096spp.png")

        def score(tag):
            return metrics(pixels(root / tag / "beam_16spp.png"), ref)["psnr"]

        self.assertGreater(score("r1"), score("base") + 10)

    def test_multi_scattering(self):
        for n in ["beam", "haze", "smoke", "liquid", "window"]:
            ref = pixels(root / "cyb2" / f"{n}_1024spp.png")
            current = pixels(root / "multi" / f"{n}_256spp.png")
            direct = pixels(root / "cyb0" / f"{n}_1024spp.png")
            self.assertGreater(metrics(current, ref)["psnr"], metrics(direct, ref)["psnr"] + 1)

    def test_exterior_light(self):
        ref = pixels(root / "cyoutsidehi" / "outside_2048spp.png")
        direct = pixels(root / "external0" / "outside_256spp.png")
        indirect = pixels(root / "external2" / "outside_256spp.png")
        self.assertGreater(metrics(indirect, ref)["psnr"], metrics(direct, ref)["psnr"] + 5)
        self.assertLess(metrics(indirect, ref)["outliers"], metrics(direct, ref)["outliers"] / 5)

    def test_spatial_density(self):
        # Old binaries silently ignored the new box and filled the world.
        for scene, minimum in [("smoke", 50), ("liquid", 35)]:
            ref = pixels(root / f"cyhi/{scene}_4096spp.png")
            m = metrics(pixels(root / f"r2q/{scene}_64spp.png"), ref)
            self.assertGreater(m["psnr"], minimum)


if __name__ == "__main__":
    unittest.main()
