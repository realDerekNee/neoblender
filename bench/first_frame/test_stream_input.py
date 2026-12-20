"""CPU-only controls for first-open expansion, PSO verification and lamp switches."""
import ctypes as ct
import gzip
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from blender_host import rebase_images
from pack import valid_bundle_hits
from shared_blend import _zstd, expand_native, expand_zstd

HERE = Path(__file__).resolve().parent


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name) / "source"
        self.dst = self.src.with_name("plain")

    def invalid(self, reader, encoded):
        self.src.write_bytes(encoded)
        with self.assertRaises(ValueError):
            reader(self.src, self.dst, time.time_ns())
        self.assertEqual(list(self.src.parent.iterdir()), [self.src])

    def valid(self, reader, encoded, plain):
        self.src.write_bytes(encoded)
        stats = reader(self.src, self.dst, time.time_ns())
        self.assertEqual(self.dst.read_bytes(), plain)
        self.assertEqual(stats["bytes"], len(plain))
        self.assertGreaterEqual(stats["ready_ms"], stats["begin_ms"])
        with self.assertRaises(FileExistsError):
            reader(self.src, self.dst, time.time_ns())
        self.assertEqual(self.dst.read_bytes(), plain)
        return stats

    @unittest.skipUnless((HERE.parents[1]/"target/release/libnbsource.dylib").exists(), "build_mesh.sh required")
    def test_native_crc_length_and_exclusive_output(self):
        raw = b"BLENDER-v403" + bytes((6 << 20) - 12)
        good = gzip.compress(raw, compresslevel=1)
        for bad in (good[:-8]+bytes(4)+good[-4:], good + good, good[:-5],
                    good[:-4]+(len(raw)-1).to_bytes(4, "little"), gzip.compress(b"x"*20)):
            self.invalid(expand_native, bad)
        stats = self.valid(expand_native, good, raw)
        self.assertEqual(stats["blocks"], 3)
        self.assertLessEqual(stats["overlap_ms"], min(stats["inflate_ms"], stats["write_ms"]))

    def test_independent_frames_keep_the_original_block_order(self):
        try:
            z = _zstd()
        except OSError:
            self.skipTest("libzstd not installed")
        compress = z.ZSTD_compress
        compress.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
        compress.restype = ct.c_size_t

        def frame(data):
            buf = ct.create_string_buffer(len(data)*2+1024)
            length = compress(buf, len(buf), data, len(data), 1)
            self.assertLess(length, len(buf))
            return buf.raw[:length]

        parts = [b"BLENDER-v503"] + [bytes([i])*((i+1)*131071) for i in range(17)]
        # Blender's seek index is a Zstandard skippable frame.
        encoded = b"".join(map(frame, parts)) + b"\x5e\x2a\x4d\x18\x03\0\0\0idx"
        self.invalid(expand_zstd, encoded[:-1])
        self.invalid(expand_zstd, encoded+b"garbage")
        self.invalid(expand_zstd, frame(b"not blender!"))
        self.valid(expand_zstd, encoded, b"".join(parts))

    def test_rebase_rejects_linked_files_and_nonimage_dependencies(self):
        image = NS(packed_file=False, filepath="//img/tex.jpg", source="FILE", has_data=False)
        data = NS(libraries=[], images=[image])
        bpy = NS(data=data, utils=NS(blend_paths=lambda **kw: []))
        rebase_images(bpy, "/project/demo.blend")
        self.assertEqual(image.filepath_raw, "/project/img/tex.jpg")
        data.libraries = [object()]
        with self.assertRaises(ValueError):
            rebase_images(bpy, "/project/demo.blend")
        data.libraries.clear()
        bpy.utils.blend_paths = lambda **kw: ["//cache/animation.abc"]
        with self.assertRaises(ValueError):
            rebase_images(bpy, "/project/demo.blend")


class ProductTests(unittest.TestCase):
    def test_no_fast_scene_substitutes_for_a_regression(self):
        from compare_six import compare_times
        speed = compare_times([80, 70, 85], [65, 73, 79])
        self.assertTrue(speed["passes"])
        self.assertEqual(speed["wins"], 2)
        self.assertFalse(compare_times([71, 82, 86], [91, 65, 84])["passes"])
        self.assertFalse(compare_times([20, 90, 100], [27, 94, 80])["passes"])
        with self.assertRaises(ValueError):
            compare_times([77, 72], [63, 74])

    def test_presets_keep_the_experimental_and_edit_paths_separate(self):
        from first_open import command, SCENE_FILES
        for scene in SCENE_FILES:
            args = dict(scene=scene, dest="out", pack="pack", backend="huge", pillow="pillow")
            before, after = command(**args, baseline=True), command(**args)
            for f in (before, after):
                self.assertNotIn("--parallel-bands", f)
                self.assertNotIn("--uncached-shaders", f)
            self.assertEqual(before[before.index("--spp") + 1], after[after.index("--spp") + 1])
            if scene in ("classroom", "monster"):
                self.assertNotIn("--native-source", command(**args, barrier=True))
            if scene in ("spring", "junk-shop"):
                self.assertIn("--overlap", after)
                self.assertNotIn("--overlap", before)
            elif scene in ("bistro", "sponza"):
                self.assertEqual(before[before.index("--mip") + 1], "160")
                self.assertEqual(after[after.index("--mip") + 1], "128")
                self.assertEqual("--source-colors" in after, scene == "sponza")
                self.assertEqual("--texture-detail" in after, scene == "sponza")
                self.assertNotIn("--texture-detail", before)
            else:
                self.assertEqual(before[before.index("--mip") + 1], after[after.index("--mip") + 1])

    def test_reject_stopped_bistro_diagnostic_before_launch(self):
        from bench.first_frame.run import check_schedule
        request = NS(scene="bistro", spp=32, height=360, group_bands=True, bounded_bands=True)
        with self.assertRaisesRegex(ValueError, "Bistro"):
            check_schedule(request)
        request.spp = 12
        check_schedule(request)

    def test_reject_stopped_sponza_schedule_before_launch(self):
        from first_open import command
        from bench.first_frame.run import check_schedule
        for before in (False, True):
            args = command("sponza", "out", pack="pack", baseline=before)
            self.assertIn("--bounded-bands", args)
            self.assertNotIn("--fine-bands", args)
        request = NS(scene="sponza", group_bands=True, fine_bands=True)
        with self.assertRaisesRegex(ValueError, "Sponza"):
            check_schedule(request)
        request.fine_bands = False
        check_schedule(request)

    def test_reject_stopped_sponza_13_before_launch(self):
        from bench.first_frame.run import check_schedule
        request = NS(scene="sponza", height=360, spp=13, bounded_bands=True, group_bands=True)
        with self.assertRaisesRegex(ValueError, "Sponza"):
            check_schedule(request)
        request.spp = 12
        check_schedule(request)

    def test_wide_inputs_not_exposed_to_the_live_service(self):
        from resident import request
        for name in ("spring", "junk-shop", "bistro", "sponza"):
            with self.assertRaises(ValueError):
                request(Path("target"), {"name": name, "tag": "first"})

    def test_only_a_verified_extended_pack_may_add_variants(self):
        self.assertTrue(valid_bundle_hits({"bundle_hit": 3}, True, True))
        self.assertFalse(valid_bundle_hits({"bundle_hit": 3}, True, False))
        self.assertFalse(valid_bundle_hits({"bundle_hit": 9}, True, True))
        for key in ("bundle_miss", "archive_miss", "archive_hit"):
            self.assertFalse(valid_bundle_hits({"bundle_hit": 3, key: 1}, True, True))

    def test_mix_color_ignores_only_an_unused_socket(self):
        with patch.dict(sys.modules, bpy=NS(), config=NS(job={}, out=Path("."))):
            fold = runpy.run_path(str(HERE.parent/"production/materials.py"))["constant_mix_color"]
        fac = NS(enabled=True, type="VALUE", is_linked=False, default_value=1.)
        a = NS(enabled=True, is_linked=True, default_value=[0., 0., 0., 1.])
        b = NS(enabled=True, is_linked=False, default_value=[1., .25, .125, 1.])
        node = NS(type="MIX", blend_type="MIX", mute=False, data_type="RGBA", clamp_factor=True,
                  clamp_result=False, inputs=[fac, a, b])
        sock = NS(is_linked=True, links=[NS(from_node=node)])
        self.assertEqual(fold(sock), b.default_value[:3])
        fac.default_value = .5
        self.assertIsNone(fold(sock))
        a.is_linked = False
        self.assertEqual(fold(sock), [.5, .125, .0625])
        node.blend_type = "ADD"
        self.assertIsNone(fold(sock))
        node.blend_type = "MIX"
        fac.is_linked = True
        self.assertIsNone(fold(sock))
