import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from height_fields import finish, pack, pixels, plan
from PIL import Image


class HeightFields(unittest.TestCase):
    def test_no_geometry_displacement_or_disabled_masking(self):
        mat = SimpleNamespace(displacement_method="DISPLACEMENT")
        self.assertIsNone(plan(mat, 1))
        mat.displacement_method = "BUMP"
        mat.cycles = SimpleNamespace(use_bump_map_correction=False)
        self.assertIsNone(plan(mat, 1))

    def test_nested_mix_shared_tile(self):
        a = np.array([[0.5, 0.2], [0.4, 0.1]], "f")
        with tempfile.TemporaryDirectory() as p:
            folder = Path(p)
            np.save(folder / "field5.npy", pack(a, 1 - a))
            np.save(folder / "field5-blue.npy", np.array([[0.8]], "f"))
            mat = dict(normal_tile=5, height_field=[0.2, 1.0, 1.0, 1])
            finish(folder, {"A": mat, "A shadow": mat.copy()})
            self.assertFalse(list(folder.glob("*.npy")))
            with Image.open(folder / "map5.png") as im:
                fields = np.asarray(im).view(">u2").astype("f") / 65535.0
            np.testing.assert_allclose(fields[..., 0], (0.8 + a) * 0.5, atol=1.0 / 65535)
            np.testing.assert_allclose(fields[..., 1], 1 - a, atol=1.0 / 65535)

    def test_y_and_transfer(self):
        rgb = np.array([[0.5, 0.4, 0.1, 1], [1, 0.5, 0.25, 1]], "f")
        source = SimpleNamespace(
            size=[1, 2],
            pixels=SimpleNamespace(foreach_get=lambda out: out.__setitem__(slice(None), rgb.ravel())),
            colorspace_settings=SimpleNamespace(name="sRGB"),
        )
        np.testing.assert_allclose(pixels(source, 2)[:, 0], [0.0508761, 0.0100228], atol=1e-6)
        source.colorspace_settings.name = "Non-Color"
        np.testing.assert_allclose(pixels(source, 2)[:, 0], [0.25, 0.1])

    def test_height_storage(self):
        a = np.array([[0.0, 0.5], [0.001, 1.0]])
        b = np.array([[1.0, 0.49998], [0.5049, 0.66]])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            np.save(folder / "field7.npy", pack(a, b))
            finish(folder, {"case": dict(normal_tile=7, height_field=[0.2, 1, 0.05, 2])})
            self.assertFalse((folder / "field7.npy").exists())
            with Image.open(folder / "map7.png") as im:
                rgba = np.array(im, "f") / 255.0
            # Use the same packed-channel arithmetic as Metal.
            out = (256 * rgba[:, :, ::2] + rgba[:, :, 1::2]) / 257
            np.testing.assert_allclose(out, np.stack([a, b], axis=2), atol=1 / 65535)

    def test_invalid(self):
        a = np.ones((2, 2))
        for other in [a[:1], a * 1.1, a * np.nan, -a]:
            with self.assertRaises(ValueError):
                pack(a, other)
