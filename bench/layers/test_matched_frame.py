import unittest

import numpy as np

from matched_frame import stats, zoom


class FrameMetrics(unittest.TestCase):
    def test_same_flip_rectangle(self):
        plane = np.zeros((480, 960, 3), dtype=np.float32)
        plane[155:305, 324:486, 0] = np.arange(162)
        a = np.asarray(zoom(plane, (405, 230), False, 1))
        b = np.asarray(zoom(plane[:, ::-1], (405, 230), True, 1))
        np.testing.assert_array_equal(a, b[:, ::-1])
        self.assertEqual(int(b[0, 0, 0]), 161)

    def test_mask_share_and_signed_color(self):
        truth = np.ones((16, 16, 3), np.float32)
        x = truth.copy()
        x[::2, :, :] = .5
        mask = x[:, :, 0] < 1
        row = stats(x, truth, 10*x, 10*truth, mask)
        self.assertEqual(row["mse_share"], 1)
        self.assertEqual(row["signed_energy_delta"], -.5)
        self.assertEqual(row["filmic_g"], -5)
        self.assertIsNone(row["block4"])
        full = stats(x, truth, 10*x, 10*truth, None)
        self.assertEqual(full["block8"], .25)
        self.assertGreater(full["nrmse"], full["block8"])

    def test_reject_wrong_frame(self):
        ref = np.ones((16, 16, 3), np.float32)
        with self.assertRaises(ValueError):
            stats(ref[:1], ref, ref, ref, None)
        ref[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            stats(ref, ref, ref, ref, None)
