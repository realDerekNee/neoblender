"""Export tests do not need an installed Blender or a GPU."""

import io
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import native
import numpy as np
import run as runner
from export_cache import (
    AtlasWriter,
    decode_png,
    link_snapshot,
    patch_scene,
    placement_edits,
    png_layout,
    rgba8,
    vector_block,
)
from native_score import require_original
from PIL import Image


class StrandVectors(unittest.TestCase):
    def test_reused_vector_storage_is_consumed_before_next_call(self):
        def paths():
            buf = [0, 0, 0]
            for i in range(6):
                buf[:] = (i, -i, 0.5 + i)
                yield buf

        expected = np.asarray([tuple(x) for x in paths()], np.float32).reshape(2, 3, 3)
        actual = vector_block(paths(), 2, 3, 3)
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_inconsistent_element_count_is_rejected(self):
        for count in (1, 3):
            with self.assertRaises(ValueError):
                vector_block([(0, 1)] * count, 2, 2)


class FrameLease(unittest.TestCase):
    def test_no_child_when_a_borrowed_lease_is_lost_or_contested(self):
        with (
            patch.object(
                runner.quiet, "prepared_pid", return_value=nullcontext(object())
            ),
            patch.object(runner.subprocess, "Popen") as child,
        ):
            for owned, competing in ((True, ["renderer"]), (False, [])):
                with (
                    patch.object(runner.quiet, "owns", return_value=owned),
                    patch.object(runner.quiet, "competing", return_value=competing),
                    self.assertRaises(RuntimeError),
                ):
                    runner.guarded([], Path("."), lease=object())
            child.assert_not_called()

    def test_both_stages_share_exactly_one_lock_and_use_fresh_inputs(self):
        request = SimpleNamespace(action="paired", tag="r5", source="base")
        pair = native.run
        held = object()
        with (
            patch.object(native, "gpu_lease", return_value=nullcontext(held)) as get,
            patch.object(native, "run") as call,
        ):
            pair(request, "spring")
        get.assert_called_once()
        self.assertEqual(len(call.call_args_list), 2)
        rows = []
        for item in call.call_args_list:
            args, key, lease = item.args
            self.assertIs(lease, held)
            self.assertEqual(key, "spring")
            rows.append((args.action, args.tag, args.source))
        self.assertEqual(rows, [("trace", "r5", "base"), ("compose", "cr5", "r5")])
        self.assertEqual(request.action, "paired")


class Atlas(unittest.TestCase):
    def test_inverse_rows_and_all_straight_alpha_pairs_match_rna(self):
        # Include every possible channel/alpha pair, including hidden colours.
        r, a = np.indices((256, 256), dtype=np.uint8)
        pixels = np.stack((r, 255 - r, r, a), axis=-1)
        buf = io.BytesIO()
        Image.fromarray(pixels).save(buf, format="PNG")
        raw = buf.getvalue()
        self.assertEqual(png_layout(raw), (256, 256, False))
        self.assertIsNone(png_layout(raw[:24] + b"\x10" + raw[25:]))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            f = SimpleNamespace(data=raw)
            im = SimpleNamespace(
                source="FILE",
                packed_file=f,
                packed_files=[f],
                is_dirty=False,
                alpha_mode="STRAIGHT",
                as_pointer=lambda: 4,
            )
            for i, space in enumerate(["sRGB", "Non-Color"]):
                writer = AtlasWriter(root, "test")
                self.assertEqual(writer.layout(im), (256, 256, False))
                writer.store(im, space, 256, 256, True, 16384, i)
                self.assertEqual(writer.finish()["pngs"], 1)
                image = root / f"node{i}.rgba"
                expected = rgba8(
                    pixels[::-1].astype(np.float32) / 255, space, "STRAIGHT"
                )
                self.assertEqual(image.read_bytes(), expected.tobytes())
                dest = root / str(i)
                dest.mkdir()
                reused = AtlasWriter(dest, "test", root)
                reused.layout(im)
                reused.store(im, space, 256, 256, True, 16384, 0)
                reused.store(im, "Raw", 256, 256, True, 16384, 1)
                self.assertEqual(reused.finish()["hits"], 1)
                self.assertTrue(image.samefile(dest / "node0.rgba"))
                self.assertFalse(image.samefile(dest / "node1.rgba"))

    def test_bilevel_masks_expand_without_row_padding(self):
        # A non-byte-aligned scanline catches treating PNG padding as pixels.
        x, y = np.indices((8, 13))
        pattern = (x + 3 * y) % 5 < 2
        data = io.BytesIO()
        Image.fromarray(pattern).save(data, format="PNG")
        self.assertEqual(png_layout(data.getvalue()), (13, 8, False))
        expected = np.repeat(pattern[::-1, :, None], 4, axis=-1)
        expected[:, :, 3] = True
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "node0.rgba"
            decode_png(data.getvalue(), "Non-Color", "STRAIGHT", output)
            self.assertEqual(
                output.read_bytes(), (expected.astype("u1") * 255).tobytes()
            )

    def test_padding_and_invalid_channels(self):
        self.assertEqual(
            rgba8(np.ones((5, 4), np.float32), "Raw", "NONE").shape, (8, 4)
        )
        with self.assertRaises(ValueError):
            rgba8(np.array([np.nan, 0, 0, 1]), "Raw", "NONE")


class Updates(unittest.TestCase):
    def setUp(self):
        graph = {
            "attribute": None,
            "uv_name": "",
            "original_coordinates": False,
            "needs": [],
        }
        self.program = {"name": "paint", "channels": [], "node_graph": graph}
        self.original = {
            "camera": [1],
            "lamps": [[1], [2]],
            "materials": [
                dict(self.program, node_instance=[i], node_attr=i) for i in range(2)
            ],
        }

    def test_preserve_all_bindings_and_omit_unchanged(self):
        changed = dict(self.program, node_transparent=True)
        delta = patch_scene(self.original, [1], [[8], [2]], {"paint": changed})
        self.assertNotIn("camera", delta)
        self.assertEqual(delta["lamps"], {"0": [8]})
        self.assertEqual([v["node_attr"] for v in delta["materials"].values()], [0, 1])
        self.assertNotIn("node_transparent", self.original["materials"][0])
        with self.assertRaises(ValueError):
            patch_scene(
                self.original,
                [1],
                [[8], [2]],
                {"paint": dict(changed, channels=[["uv", "new"]])},
            )
        with self.assertRaises(ValueError):
            patch_scene(self.original, [1], [], {})

    def test_all_material_slots_move_but_no_other_placement_changes(self):
        assets = [{"name": n, "stride": 0} for n in ("lamp", "door", "door")]
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = np.zeros((3, 16), dtype="<f4")
            data[:, 12] = [1, 0, 2]
            path = base / "instances.bin"
            data.tofile(path)
            moved = {"door": [3, 2, 1]}
            delta = placement_edits(base, assets, moved)
            self.assertEqual(delta, {"0": [3, 2, 1], "2": [3, 2, 1]})
            self.assertEqual(placement_edits(base, assets, {"door": [0, 0, 0]}), {})
            self.assertEqual(data.tobytes(), path.read_bytes())
            data[1, 12] = 1
            data.tofile(path)
            with self.assertRaises(ValueError):
                placement_edits(base, assets, moved)
            with self.assertRaises(ValueError):
                placement_edits(base, assets, {"missing": [3, 2, 1]})

    def test_delta_has_no_profile_or_timing_credit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dest = base / "snapshot"
            dest.mkdir()
            for name in ["instances", "corners", "channels", "points", "roots", "arcs"]:
                (base / f"{name}.bin").write_bytes(b"geometry")
            (base / "native.json").write_text(json.dumps(self.original))
            info = link_snapshot(base, dest, {"camera": [2]})
            self.assertEqual(info["linked"], 6)
            self.assertTrue((base / "points.bin").samefile(dest / "points.bin"))
            export = {"args": {"action": "capture", "source": "capture"}}
            require_original(base, export, {})
            with self.assertRaises(ValueError):
                require_original(dest, export, {})
            with self.assertRaises(ValueError):
                require_original(base, export, {"replay": {}})
            export["args"]["edits"] = {"lens": 52}
            with self.assertRaises(ValueError):
                require_original(base, export, {})


class VolumeTextureTests(unittest.TestCase):
    def test_generated_volume_frame_uses_authored_texture_space(self):
        from export_cache import volume_texture_frame

        mesh = SimpleNamespace(
            texspace_location=(2, -1, 0), texspace_size=(4, 0, 0.125)
        )
        origin, scale = volume_texture_frame(mesh)
        self.assertEqual(origin, [-2.0, -1.0, -0.125, 0.0])
        self.assertEqual(scale, [0.125, 0.0, 4.0, 0.0])
        mesh.texspace_size = (float("nan"), 1, 1)
        with self.assertRaises(ValueError):
            volume_texture_frame(mesh)
