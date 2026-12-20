import unittest

from verify_round import check_cold


class ColdRequest(unittest.TestCase):
    def setUp(self):
        self.stages = dict(library=280., pipeline=1140., denoiser_compile=201.)
        self.capture = dict(launch_ns=83, stages=dict(blender_start_ms=720.), capture_ms=1220.)
        self.row = dict(variant=83, first_stages=self.stages, file_to_png_ms=2099., launch_to_png_ms=2099.,
                        refinement=dict(file_to_full_ms=3100.))

    def test_fresh_compile_once(self):
        seen = set()
        check_cold(self.row, self.capture, seen)
        self.assertEqual(seen, {83})
        with self.assertRaises(ValueError):
            check_cold(self.row, self.capture, seen)

    def test_reject_reuse_and_omitted_work(self):
        for k in ("archive", "pipeline_pack", "resident", "cache_hit", "blender_pool"):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_cold(dict(self.row, **{k: True}), self.capture, set())
        for k, value in (("pipeline", 0.), ("denoiser_compile", float("nan")), ("bundle_hit", 1),
                         ("archive_miss", 1), ("library", -1)):
            with self.subTest(k=k), self.assertRaises(ValueError):
                check_cold(dict(self.row, first_stages=dict(self.stages, **{k: value})), self.capture, set())
        for change in (dict(launch_ns=84), dict(stages=dict(blender_start_ms=0.)), dict(capture_ms=2200.)):
            with self.assertRaises(ValueError):
                check_cold(self.row, dict(self.capture, **change), set())
