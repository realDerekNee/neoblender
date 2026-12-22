"""python3 interop/web/test_bake_checks.py"""
import unittest

import numpy as np

from bake_checks import Passes, emitting_ids, material_means


class EmittingIds(unittest.TestCase):
    def page(self):
        ids = np.zeros((64, 64), np.float32)
        ids[2:30, 2:30], ids[2:30, 30:58], ids[40:60, 4:40] = 1, 2, 3
        return ids

    def test_only_what_glows(self):
        ids = self.page()
        self.assertEqual(emitting_ids(ids, ids == 2), {2})
        self.assertEqual(emitting_ids(ids, ids < 0), set())

    def test_a_neighbours_light_on_the_line_between_two(self):
        ids = self.page()
        lit = ids == 2
        lit[2:30, 29] = True  # material 1's last column took some of material 2's
        self.assertEqual(emitting_ids(ids, lit), {2})

    def test_mixed_numbers_say_nothing(self):
        # Texels between islands average the numbers around them: 1.5 is not material 2 (nor "can't tell").
        ids = self.page()
        ids[32, 4:20] = 1.5
        lit = np.isin(ids, (3, 1.5))
        self.assertEqual(emitting_ids(ids, lit), {3})

    def test_numbers_cut_by_a_clamp(self):
        ids = np.minimum(self.page() * 3, 5.5)  # 3, 6, 9: the last two both read 5.5
        self.assertIsNone(emitting_ids(ids, ids > 0))

    def test_a_part_too_thin_for_a_solid_texel(self):
        ids = self.page()
        ids[62, 4:50] = 4
        self.assertEqual(emitting_ids(ids, ids == 4), {4})


class MaterialMeans(unittest.TestCase):
    def test_each_its_own(self):
        ids, v = np.zeros((8, 8), np.float32), np.full((8, 8), 9.0, np.float32)
        ids[:2], ids[4:6] = 1, 3
        ids[3] = 1.5  # between two islands: nobody's
        v[0], v[1], v[4:6] = 0.2, 0.4, 1.35
        m = material_means(v, ids)
        self.assertEqual(set(m), {1, 3})
        self.assertAlmostEqual(m[1], 0.3, 5)
        self.assertAlmostEqual(m[3], 1.35, 5)


class LostWork(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(3)
        y, x = np.mgrid[0:512, 0:512] / 512
        light = np.stack([0.02 + x * y] * 3, axis=2).astype(np.float32)
        light[300:360, 100:400] = 0  # no island there
        self.parts = [(light * r.gamma(2, 0.5, light.shape)).astype(np.float32) for _ in range(6)]  # ~2 samples' noise

    def run_passes(self, parts):
        p, again = Passes(), []
        for i, part in enumerate(parts):
            again += p.add(i, part)
        return p, again

    def test_noise_is_not_damage(self):
        self.parts[4][10, 10] = 900  # a firefly
        p, again = self.run_passes(self.parts)
        self.assertEqual(again, [])
        np.testing.assert_allclose(p.finish(), sum(self.parts), rtol=1e-5)

    def test_a_pass_with_dark_patches_is_baked_again(self):
        for at in (0, 1, 2, 4):
            parts = [q.copy() for q in self.parts]
            parts[at][380:470, 200:420] = 0  # 7.5% of the page
            p, again = self.run_passes(parts)
            self.assertEqual([k for k, _ in again], [at])
            self.assertEqual(p.add(at, self.parts[at], was=again[0][1]), [])
            np.testing.assert_allclose(p.finish(), sum(self.parts), rtol=1e-5)

    def test_a_pass_a_little_darker_all_over_is_baked_again(self):
        for at, kept in ((0, 0.91), (2, 0.97), (5, 0.91)):
            parts = [q.copy() for q in self.parts]
            parts[at] *= kept
            parts[at][10, 10] = 900  # a firefly doesn't make up for it
            p, again = self.run_passes(parts)
            self.assertEqual([k for k, _ in again], [at])
            self.assertEqual(p.add(at, self.parts[at], was=again[0][1]), [])
            np.testing.assert_allclose(p.finish(), sum(self.parts), rtol=1e-5)

    def test_a_pass_with_a_grey_of_its_own_is_baked_again(self):
        for at, grey in ((0, 0.3), (4, 0.3), (5, 2.0)):
            parts = [q.copy() for q in self.parts]
            parts[at][320:, :260] += grey  # 19% of the page
            p, again = self.run_passes(parts)
            self.assertEqual([k for k, _ in again], [at])
            self.assertEqual(p.add(at, self.parts[at], was=again[0][1]), [])
            np.testing.assert_allclose(p.finish(), sum(self.parts), rtol=1e-5)

    def test_a_pass_that_lost_samples_here_and_there(self):
        parts = [q.copy() for q in self.parts]
        parts[4][np.random.default_rng(5).random((512, 512)) < 0.09] = 0
        self.assertEqual([k for k, _ in self.run_passes(parts)[1]], [4])

    def test_damaged_twice_and_then_trusted(self):
        parts = [q.copy() for q in self.parts]
        parts[4][380:470, 200:420] = 0
        p, [(k, was)] = self.run_passes(parts)
        other = self.parts[4].copy()
        other[100:300, 300:500] = 0
        self.assertEqual([j for j, _ in p.add(k, other, was=was)], [4])
        self.assertEqual(p.add(k, self.parts[4], trust=True), [])
        np.testing.assert_allclose(p.finish(), sum(self.parts), rtol=1e-5)

    def test_the_same_again_is_its_own_noise(self):
        parts = [q.copy() for q in self.parts]
        parts[3][380:470, 200:420] = 0
        p, [(k, was)] = self.run_passes(parts)
        self.assertEqual(p.add(k, parts[3], was=was), [])
        np.testing.assert_allclose(p.finish(), sum(parts), rtol=1e-5)

    def test_two_passes_are_summed(self):
        p, again = self.run_passes(self.parts[:2])
        self.assertEqual(again, [])
        np.testing.assert_allclose(p.finish(), sum(self.parts[:2]), rtol=1e-5)

    def test_an_unlit_page(self):
        p, again = self.run_passes([np.zeros((512, 512, 3), np.float32)] * 4)
        self.assertEqual((again, float(p.finish().max())), ([], 0.0))


if __name__ == "__main__":
    unittest.main()
