"""A different engine's bias must be visible to the movie timing gate."""
from pathlib import Path
import unittest
import numpy as np

from movie_times import common_reference_ratio, ratios
from quality import cycles_reference, shared_scores


class SharedReference(unittest.TestCase):
    def test_constant_cast_cannot_hide_behind_matching_noise(self):
        ref = np.repeat(np.arange(32, 160, 2, dtype="f").reshape(8, 8, 1), 3, axis=2)
        noisy = ref.copy()
        noisy[::2] += 1
        noisy[1::2] -= 1
        scores = shared_scores(noisy + [3., 0., 0.], noisy, ref)
        self.assertEqual(scores['nb_centered_rmse'], scores['cycles_centered_rmse'])
        self.assertEqual(scores['nb_bias_r'], 3.)
        self.assertEqual(scores['cycles_bias_r'], 0.)
        self.assertAlmostEqual(scores['cycles_db'] - scores['nb_db'], 10*np.log10(4))
        self.assertEqual(ratios(True, [], 1, 3, .1, scores['nb_db'], scores['cycles_db']), (None, None))

    def test_cost_ratio_requires_shared_set_and_clean_complete_triple(self):
        def ratio(passed=True, overlap=(), db=38.241, isolated=True, root=Path('ref')):
            return common_reference_ratio(passed, overlap, 6, 11, 1, 38.24, db,
                                          isolated_triple=isolated, reference_root=root)

        self.assertEqual(ratio(), 2)
        for invalid in (ratio(passed=False), ratio(overlap=[('1', 'Blender')]),
                        ratio(db=38.2459), ratio(root=None), ratio(isolated=False)):
            self.assertIsNone(invalid)

    def test_no_cross_engine_fallback_or_broadcast(self):
        work, film, new = map(Path, ['scratch', 'film', 'refs'])
        self.assertEqual(cycles_reference(work, film, 'fast', 12), work/'cy-fast/r512/012.png')
        self.assertEqual(cycles_reference(work, film, 'phone', 90), film/'q/cycref_f90.png')
        self.assertEqual(cycles_reference(work, film, 'detail', 12, new), new/'detail/r2048/012.png')
        ref = np.zeros((8, 8, 3), 'f')
        with self.assertRaises(ValueError):
            shared_scores(ref[:, :1], ref, ref)
