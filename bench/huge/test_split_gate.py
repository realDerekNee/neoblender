import unittest

from audit import SEEDS
from split_gate import assess


class SplitAcceptance(unittest.TestCase):
    def setUp(self):
        self.split = {"signed_cross": 0.002}
        self.signal = {
            "energy": 1,
            "channel": [-0.5, 2, -0.3],
            "worst_block": 5.99,
            "nrmse": 16.4,
            "passed": False,
        }
        self.rows = [{"seed": seed, "neo": 34.0, "cycles": 37.0} for seed in SEEDS]

    def gate(self):
        return assess(self.split, self.signal, self.rows, True)

    def test_raw_noise_is_reported_but_is_not_bias(self):
        self.assertTrue(self.gate()["full_and_display"])
        self.split["signed_cross"] = 0.00361
        self.assertFalse(self.gate()["bias"])
        self.split["signed_cross"] = float("nan")
        self.assertFalse(self.gate()["bias"])

    def test_do_not_hide_an_outlier_seed(self):
        self.rows[0]["neo"] = 37.01
        self.assertFalse(self.gate()["noise"])
        self.rows.pop(0)
        self.assertFalse(self.gate()["noise"])

    def test_guards_retained(self):
        self.assertFalse(
            assess(self.split, self.signal, self.rows, False)["full_and_display"]
        )
        self.signal["channel"][1] = -3.01
        self.assertFalse(self.gate()["bias"])
        self.signal["channel"][1] = 0
        self.signal["worst_block"] = 6.01
        self.assertFalse(self.gate()["bias"])
