"""Offline invariants. The scene and graph jobs additionally exercise actual Blender and Metal."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenEXR
import run
from compare import channel_scores, composite_scores, matte_scores, rgb_distribution
from composite import (
    Unsupported,
    blur,
    bright_contrast,
    composite,
    histogram,
    horizontal_lens,
    lift_gamma_gain,
)
from film import (
    crypto,
    develop,
    matte_bits,
    murmur,
    read_exr,
    requested_passes,
    vectors,
    write_exr,
)


def socket(name, kind, default, link=None):
    return {
        "identifier": name,
        "name": name,
        "type": kind,
        "value": default,
        "link": link,
    }


def node(op, *inputs, props=None, **kw):
    return {"op": op, "props": props or {}, "mute": False, "inputs": inputs, **kw}


def graph():
    nodes = {}
    for l in ["Fore", "Back"]:
        nodes[l] = node(
            "CompositorNodeRLayers",
            props={"layer": l},
            outputs={"Image": ["Image", "RGBA", None]},
        )
    nodes["over"] = node(
        "CompositorNodeAlphaOver",
        socket("Background", "RGBA", None, ["Back", "Image"]),
        socket("Foreground", "RGBA", None, ["Fore", "Image"]),
        socket("Factor", "VALUE", 0.5),
        socket("Type", "MENU", "Over"),
        socket("Straight", "BOOLEAN", False),
    )
    nodes["sink"] = node(
        "NodeGroupOutput",
        socket("Image", "RGBA", None, ["over", "Image"]),
        props={"is_active_output": True},
    )
    return {
        "scene": "Test",
        "compositing": True,
        "graph": nodes,
        "layers": [{"name": l, "enabled": True} for l in ["Fore", "Back"]],
    }


class Layers(unittest.TestCase):
    def test_side_chart_matches_bottom_up_packed_rgba(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            colors = np.array([[[21, 23, 42], [8, 10, 3]], [[0, 1, 2], [5, 3, 1]]], np.uint8)
            Image.fromarray(colors).save(d / "map0.png")
            slot = dict(index=1, tile=0, side=2)
            spec = dict(materials={"a": dict(side_input=slot)}, tiles=1, node_images=2)
            run.side_inputs(d, spec)
            raw = np.fromfile(d / "node1.rgba", np.uint8).reshape(2, 2, 4)
            np.testing.assert_array_equal(raw[..., :3], colors[::-1])
            self.assertTrue((raw[..., 3] == 255).all())
            slot["index"] = 2
            with self.assertRaises(ValueError):
                run.side_inputs(d, spec)

    def test_hdr_spikes_count_without_clipping_or_changing_alpha(self):
        ref = np.zeros((10, 10, 4), np.float32)
        image = ref.copy()
        image[..., 3] = 3
        self.assertIsNone(rgb_distribution(image, ref)["top_1pct_squared_error_share"])
        image[2, 8, 0] = 7
        ref[5, 1, 2] = 1
        result = rgb_distribution(image, ref)
        self.assertEqual(result["worst_xy_from_top_left"], [8, 2])
        self.assertEqual(result["pixels_above_one_either"], 1)
        self.assertAlmostEqual(result["top_1pct_squared_error_share"], 49 / 50)
        self.assertAlmostEqual(result["above_one_squared_error_share"], 49 / 50)
        self.assertEqual(image[2, 8].tolist(), [7, 0, 0, 3])

    def test_legacy_mixed_subsurface_fallback_is_explicit(self):
        scene = {
            "materials": {
                "stem": dict(transmission=0.3, subsurface_weight=1.0),
                "metal": dict(metallic=0.2, subsurface_weight=0.4),
                "skin": dict(transmission=0.0, subsurface_weight=0.7),
                "compiled": dict(node_graph={}, transmission=0.2, subsurface_weight=0.5),
            },
            "notes": [],
        }
        self.assertTrue(run.adapt_legacy_scattering(scene))
        self.assertFalse(run.adapt_legacy_scattering(scene))
        self.assertEqual([row[0] for row in scene["notes"]], ["stem", "metal"])
        self.assertEqual(scene["materials"]["stem"], dict(transmission=0.3))
        self.assertEqual(scene["materials"]["metal"], dict(metallic=0.2))
        self.assertEqual(scene["materials"]["skin"]["subsurface_weight"], 0.7)
        self.assertEqual(scene["materials"]["compiled"]["subsurface_weight"], 0.5)

    def setUp(self):
        self.passes = {
            "Fore.Combined": np.array([[[0.2, 0, 0, 0.25]]], np.float32),
            "Back.Combined": np.array([[[0, 0.6, 0, 1]]], np.float32),
        }

    def test_hash_and_matte_exponents(self):
        self.assertEqual(murmur("foo"), 0xF6A5C420)
        self.assertEqual(murmur("hello"), 0x248BFA47)
        self.assertEqual(matte_bits(""), 0x00800000)

    def test_crypto_signed_bits_and_ranking(self):
        bins = np.zeros((2, 1, 1, 3), np.float32)
        bins[:, 0, 0] = [[1, 1, 0], [2, 3, 0]]
        passes, meta = crypto(bins, {"a": 1, "foo": 2}, 4, "Front.CryptoObject")
        name = "Front.CryptoObject00"
        self.assertEqual(passes[name].view(np.uint32)[0, 0, 0], murmur("foo"))
        np.testing.assert_array_equal(passes[name][0, 0, 1::2], [0.75, 0.25])
        self.assertIn("Front.CryptoObject", meta.values())
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.exr"
            write_exr(p, passes, meta)
            got = read_exr(p)
            np.testing.assert_array_equal(got[name].view(np.uint32), passes[name].view(np.uint32))
            rows = list(channel_scores(got, passes))
            self.assertEqual(rows[1]["mismatch"], 0.0)
            self.assertEqual(rows[0]["rmse"], 0.0)

    def test_over_premultiplied_hdr(self):
        g = graph()
        g["graph"]["unused"] = node("unconnected")
        np.testing.assert_allclose(composite(g, self.passes), [[[0.1, 0.525, 0, 1]]], rtol=1e-6)

    def test_unsupported_link_fails(self):
        g = graph()
        g["graph"]["over"]["op"] = "Unknown"
        with self.assertRaises(Unsupported):
            composite(g, self.passes)

    def test_nested_group_and_mute(self):
        g = graph()
        sub = {
            "input": node("NodeGroupInput"),
            "out": node(
                "NodeGroupOutput",
                socket("result", "RGBA", None, ["input", "source"]),
                props={"is_active_output": True},
            ),
        }
        g["graph"]["group"] = node(
            "CompositorNodeGroup",
            socket("source", "RGBA", None, ["over", "Image"]),
            group=sub,
        )
        g["graph"]["sink"]["inputs"][0]["link"] = ["group", "result"]
        g["graph"]["over"].update(mute=True, bypass={"Image": 1})
        np.testing.assert_array_equal(composite(g, self.passes), self.passes["Fore.Combined"])
        self.assertEqual(histogram(g["graph"])["NodeGroupOutput"], 2)

    def test_blur_preserves_uniform(self):
        a = np.full((5, 8, 4), 1.2, np.float32)
        np.testing.assert_allclose(blur(a, [12, 12]), a)

    def test_vectors_follow_mesh_chunks(self):
        p = np.zeros((2, 4, 3))
        m = np.stack([np.eye(4)] * 3)
        m[:, 0, 3] = [0, -0.5, 0.75]
        v = vectors(p, np.full((2, 4), 2), [["key", 65537]], [{"projection": m}])
        np.testing.assert_allclose(v[0, 0], [-1, 0, -1.5, 0])

    def test_multipart_exr_reads_every_view_layer(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "layers.exr"
            parts = [
                OpenEXR.Part({"name": l}, {l + ".Depth.Z": np.full((4, 7), i, dtype=np.float32)})
                for i, l in enumerate(["First", "Second"])
            ]
            OpenEXR.File(parts).write(str(path))
            out = read_exr(path)
            self.assertEqual(set(out), {"First.Depth", "Second.Depth"})
            self.assertTrue((out["Second.Depth"] == 1).all())

    def test_mattes_respect_material_only_layer_and_dots(self):
        row = {"name": "Set.One", "passes": ["cryptomatte_material", "emit", "z"], "denoising_data": False}
        p = {
            "Set.One." + k: 0
            for k in [
                "Combined",
                "CryptoMaterial01",
                "CryptoAsset00",
                "Emission",
                "Depth",
                "Denoising Albedo",
            ]
        }
        m = {
            "cryptomatte/0000000/name": "Set.One.CryptoMaterial",
            "cryptomatte/0000000/hash": "foo",
            "cryptomatte/0000001/name": "Set.One.CryptoAsset",
        }
        values, headers = requested_passes(row, p, m)
        self.assertEqual(
            set(values), {"Set.One.Combined", "Set.One.Emission", "Set.One.Depth", "Set.One.CryptoMaterial01"}
        )
        self.assertEqual(len(headers), 2)

    def test_depth_comparison_ignores_nonoverlap(self):
        a = np.array([[[1.0], [1.0e10]]])
        b = np.array([[[1.5], [5.0]]])
        rows = list(channel_scores({"A.Depth": a}, {"A.Depth": b}))
        self.assertEqual(rows[1]["n"], 1)
        self.assertEqual(rows[1]["mae"], 0.5)
        self.assertEqual(rows[0]["mae"], 0.5)

    def test_composite_prefix_and_dark_rgb(self):
        base = np.array([[[0.01, 0.01, 0.01, 1.0]]])
        black = np.array([[[0.0, 0.0, 0.0, 1.0]]])
        key = "Composite A.Combined"
        rows = list(channel_scores({key: black}, {key: base, "Composite.Combined": base}))
        self.assertEqual([r["pass_name"] for r in rows], [key, key + ".RGB", key + ".A"])
        rgba, rgb, alpha = composite_scores("Composite.native", black, base)
        self.assertLess(rgba["nrmse"], 0.02)
        self.assertEqual(rgb["nrmse"], 1.0)
        self.assertEqual(alpha["nrmse"], 0.0)

    def test_neutral_color_filters(self):
        rgb = np.array([[[0.001, 0.24, 3.0]]])
        np.testing.assert_allclose(bright_contrast(rgb, 0, 0), rgb)
        np.testing.assert_allclose(lift_gamma_gain(rgb, 1, 1, 1), rgb, rtol=1.0e-6)
        image = np.concatenate([rgb, np.ones_like(rgb[..., :1])], axis=-1)
        np.testing.assert_allclose(horizontal_lens(image, np.array([0.0])), image)

    def test_matte_extraction_ignores_rank_but_detects_wrong_id(self):
        name = "Hero.CryptoMaterial00"
        ref = {name: np.array([[[1.0, 0.5, 2.0, 0.5]]], np.float32)}
        actual = {name: ref[name][..., [2, 3, 0, 1]]}
        self.assertEqual(next(matte_scores(actual, ref))["mae"], 0.0)
        actual[name][..., 0] = 3.0
        self.assertEqual(next(matte_scores(actual, ref))["mae"], 1.0)

    def test_vector_missing_transform_keeps_other_tracks(self):
        m = np.stack([np.eye(4)] * 3)
        m[1, 0, 3] = -1.0
        rows = [["a", 1], ["b", 1]]
        stacks = [{}, {"projection": m}]
        p = np.zeros((1, 2, 3))
        v = vectors(p, np.array([[1, 2]]), rows, stacks)
        np.testing.assert_array_equal(v[0, :, 0], [0, -1])
        with self.assertRaises(ValueError):
            vectors(p, np.array([[0, 3]]), rows, stacks)

    def test_truncated_film_fails(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "layer.nbf").write_bytes(bytes(20))
            (folder / "scene.json").write_text(json.dumps({"height": 1, "width": 1}))
            with self.assertRaises(ValueError):
                develop(folder)

    def test_lease_requires_both_parent_locks(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "target").mkdir()
            local = base / "target" / "layers.lock"
            global_lock = base / "gpu.lock"
            with (
                patch.object(run, "HERE", base / "bench" / "layers"),
                patch.dict(os.environ, NB_BENCH_LOCK=str(global_lock)),
            ):
                self.assertFalse(run.parent_has_lease())
                local.write_text(str(os.getppid()))
                global_lock.write_text("0")
                self.assertFalse(run.parent_has_lease())
                global_lock.write_text(str(os.getppid()))
                self.assertTrue(run.parent_has_lease())


if __name__ == "__main__":
    unittest.main()
