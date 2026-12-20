"""Catch a clamped Studio control or a mixed raw/beauty pair before scoring."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Object
from unittest.mock import patch

import product_controls
import stills


class ProductControls(unittest.TestCase):
    def setUp(self):
        c = Object(sample_clamp_direct=0, sample_clamp_indirect=10, blur_glossy=1, max_bounces=12,
                   volume_bounces=0, transparent_max_bounces=8, min_light_bounces=0, min_transparent_bounces=0,
                   glossy_bounces=4, diffuse_bounces=4, transmission_bounces=12, device="GPU", seed=0,
                   caustics_refractive=True, caustics_reflective=True)
        self.scene = Object(cycles=c, render=Object(dither_intensity=1), frame_current=1,
                            frame_start=1, frame_set=lambda i: None, view_settings=Object(view_transform="AgX"))
        self.prefs = Object(devices=[Object(type="METAL", name="GPU", use=True),
                                     Object(type="CPU", name="CPU", use=False)])

    def test_saved_studio_controls_are_preserved(self):
        with self.assertRaises(ValueError):
            product_controls.receipt(self.scene, self.prefs)
        t = product_controls.configure(self.scene, self.prefs)
        self.assertEqual(t["controls"], [0, 10, 1])
        self.assertEqual(t["depth"], [12, 4, 4, 12, 0, 8])
        for change in (dict(controls=[0, 10, 0]), dict(controls=[0, 0, 1]),
                       dict(depth=[12, 8, 4, 12, 0, 8]), dict(device="CPU"), dict(metal=[])):
            with self.assertRaises(ValueError):
                product_controls.check(t | change)

    def test_mixed_devices_are_rejected(self):
        self.prefs.devices[1].use = True
        with self.assertRaises(ValueError):
            product_controls.configure(self.scene, self.prefs)

    def test_reference_and_control_must_correspond(self):
        (stills.ROOT / ".integrate").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=stills.ROOT / ".integrate") as work:
            root = Path(work)
            with patch.object(stills, "BASE", root):
                dest = root / "stills"
                ref = root / "references" / "perfume_glass"
                ref.mkdir(parents=True)
                png = ref / "common.png"
                png.write_bytes(b"png")
                npy = png.with_suffix(".npy")
                npy.write_bytes(b"raw")
                blend = root / "blend" / "perfume_glass.blend"
                blend.parent.mkdir()
                blend.write_bytes(b"blend")
                (root / "revision.txt").write_text("test")
                t = product_controls.configure(self.scene, self.prefs)
                (root / "saved-controls.json").write_text(json.dumps({"perfume_glass": t["source"]}))
                row = dict(transport=t, blender="5", spp=8192, adaptive=False, denoiser="NONE",
                           w=1280, h=720, device="METAL", chunks=16, chunk_means=list(range(16)))
                info = dict(head="test", row=row, args=dict(chunk=512), chunks=list(range(16)), png=stills.digest(png), linear=stills.digest(npy),
                            source=stills.digest(blend))
                (ref / "receipt.json").write_text(json.dumps(info))
                control = dict(transport=t, blender="5", gpus=["GPU"])
                self.assertEqual(stills.reference(dest, "perfume_glass", control), png)
                for bad in (dict(blender="4"), dict(transport=t | dict(controls=[0, 0, 0]))):
                    with self.assertRaises(ValueError):
                        stills.reference(dest, "perfume_glass", control | bad)
                npy.write_bytes(b"stale")
                with self.assertRaises(ValueError):
                    stills.reference(dest, "perfume_glass", control)
