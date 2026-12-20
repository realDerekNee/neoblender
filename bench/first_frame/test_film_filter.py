"""CPU-only tests for phase reconstruction and first-open flags."""
import unittest
from unittest.mock import patch

import numpy as np

import film_filter
from first_open import command


class FilmTests(unittest.TestCase):
    def test_progress_observes_the_log_without_signalling_a_partial_film(self):
        import io
        from instanced_preview import record_progress

        lines = ["Ready for build 130 MiB\n", "Ready to trace at 475 ms\n", "samples 8\n", "RESULT {}\n"]
        out, marks = io.StringIO(), {}
        with patch("instanced_preview.time.time_ns", side_effect=[2000000, 4000000, 6000000]):
            record_progress(lines, out, 1000000, marks)
        self.assertEqual(marks, {"build_ms": 1, "trace_ms": 3, "result_ms": 5})
        self.assertEqual(out.getvalue(), "".join(lines))

    def test_phase_indices_are_a_permutation_including_odd_edges(self):
        for n in range(1, 65):
            index = film_filter.phase_order(n)
            np.testing.assert_array_equal(np.sort(index), np.arange(n))
            np.testing.assert_array_equal(index[:(n + 1) // 2], np.arange(0, n, 2))
            np.testing.assert_array_equal(index[(n + 1) // 2:][::-1], np.arange(1, n, 2))

    def test_phase_pack_and_inverse_preserve_alpha_and_radiance(self):
        pixels = np.random.default_rng(183).random((49, 65, 4), dtype=np.float32)
        original = pixels.copy()
        with patch.object(film_filter, "denoise") as oidn:
            result = film_filter.develop(pixels, "", True)
            self.assertEqual(oidn.call_count, 2)
            packed = oidn.call_args_list[0].args[0]
            self.assertTrue(packed.flags.c_contiguous)
            self.assertFalse(np.shares_memory(packed, pixels))
            np.testing.assert_array_equal(packed[:25, :33], original[::2, ::2])
        self.assertEqual(result["phases"], 4)
        np.testing.assert_array_equal(pixels, original)

    def test_flat_or_independent_film_uses_one_pass(self):
        noise = np.random.default_rng(91).random((62, 58, 4), dtype=np.float32)
        for pixels, shared in [(noise, False), (np.ones_like(noise), True), (noise[:17], True)]:
            with patch.object(film_filter, "denoise") as oidn:
                result = film_filter.develop(pixels, "", shared)
                self.assertEqual(result["phases"], 1)
                oidn.assert_called_once_with(pixels, "")

    def test_filter_never_blends_alpha(self):
        def process(pixels, _):
            pixels[:, :, :3] = .5

        pixels = np.random.default_rng(15).random((60, 45, 4), dtype=np.float32)
        alpha = pixels[:, :, 3].copy()
        with patch.object(film_filter, "denoise", process):
            info = film_filter.develop(pixels, "", True)
        self.assertEqual(info["phases"], 4)
        np.testing.assert_array_equal(pixels[:, :, 3], alpha)
        np.testing.assert_allclose(pixels[:, :, :3], .5)

    def test_manifest_presets_do_not_change_the_control(self):
        for scene in ("junk-shop", "spring"):
            opts = dict(scene=scene, dest="out", backend="huge", pillow="pil")
            a, b = command(**opts, baseline=True), command(**opts)
            for flag in ("--eval-threads", "--phase-filter", "--direct-manifest"):
                self.assertNotIn(flag, a)
                self.assertIn(flag, b)
            self.assertNotIn("--native-source", a)
            self.assertEqual("--native-source" in b, scene == "spring")
            self.assertEqual(a[a.index("--spp") + 1], b[b.index("--spp") + 1])
