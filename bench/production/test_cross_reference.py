import json
import tempfile
import unittest
from pathlib import Path

from cross_reference import compare, db, validate
from PIL import Image
from score import proposal, reference_gate


class CrossReference(unittest.TestCase):
    def setUp(self):
        self.engines = ["cycles", "neo", "cycles"]
        self.jobs = [
            dict(
                name="demo",
                tag=f"{e}_512r",
                height=1080,
                width=1920,
                frame=1,
                agx_exact=True,
                exposure=0.3,
                ref=True,
                spp=32,
                chunks=16,
                parts=4,
                seeds=list(range(16 * i, 16 * i + 16)),
                profile="scene",
                applied_profile="scene",
                controls=[5, 10, 1],
                source_controls=[5, 10, 1],
            )
            for i, e in enumerate(self.engines)
        ]

    def test_reference_gate(self):
        self.assertFalse(reference_gate(40, 42, 42, 0))
        self.assertFalse(reference_gate(41, float("nan"), 41, 0))
        self.assertFalse(reference_gate(41, 42, 40.99, 0))
        self.assertFalse(reference_gate(41, 42, 41, 0.251))
        self.assertFalse(reference_gate(41, 42, 41, -1))
        self.assertTrue(reference_gate(41, 42, 41, 0.25))
        self.assertNotEqual(proposal({}), proposal(dict(sun_sampling="split")))
        self.assertNotEqual(proposal({}), proposal(dict(cubic_ribbons=True)))

    def test_raw_1080(self):
        self.assertEqual(validate(self.jobs, self.engines), ("scene", [5, 10, 1]))
        self.assertIsNone(db(-1))
        self.assertAlmostEqual(db(65025 * 10**-3.5), 35)

    def test_bad_films(self):
        for key, bad in dict(
            width=1080,
            frame=3,
            agx_exact=False,
            runs=2,
            exposure=0.31,
            name="other",
            ref=False,
            spp=16,
            chunks=8,
            parts=3,
            controls=[5, 0, 0],
            region=[0, 0, 1920, 1080],
            probe=True,
            denoise=True,
            denoiser="oidn",
            tag="cycles_512r",
            seeds=[0] * 16,
        ).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate([self.jobs[0], dict(self.jobs[1], **{key: bad})], self.engines[:2])

    def test_repeat_must_be_independent(self):
        self.jobs[2]["seeds"][0] = self.jobs[0]["seeds"][-1]
        with self.assertRaises(ValueError):
            validate(self.jobs, self.engines)

    def test_full_gate_uses_raw_film_and_checks_development(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = dict(width=8, height=1080, frame=1, exposure=0.3, limits=dict(clamp=[5, 10], blur=1))
            (root / "scene.json").write_text(json.dumps(capture))
            for i, j in enumerate(self.jobs[:2]):
                p = root / j["tag"]
                p.with_suffix(".json").write_text(json.dumps(dict(j, width=8)))
                # Halves have a small offset, delivered films a large one.
                for name, value in [
                    ("", 50 + 20 * i),
                    (".blender", 51 + 20 * i),
                    (".a", 48 + i),
                    (".b", 52 + i),
                ]:
                    Image.new("RGB", (8, 1080), (value,) * 3).save(p.with_suffix(name + ".png"))
            row = compare(root, root)
            self.assertAlmostEqual(row["raw_db"], db(20**2))
            self.assertEqual(row["reference_status"], "diagnostic")
            Image.new("RGB", (8, 1080), (72,) * 3).save(root / "neo_512r.blender.png")
            with self.assertRaisesRegex(ValueError, "development"):
                compare(root, root)
