"""Regression cases for reporting timed comparisons, with no GPU dependencies."""

import unittest

from glass_equal import comparison


def frame(role="cycles", cap=8192, ms=1000, **changes):
    return {
        "scene": "gate",
        "w": 640,
        "role": role,
        "tag": "test",
        "cap": cap,
        "first_ms": ms,
        "psnr": 42.1,
        "ssim": 0.98,
        "edge": 32.0,
        "subject": 40.0,
        "receiver": 38.0,
        **changes,
    }


class Qualification(unittest.TestCase):
    def test_better_global_score_does_not_buy_a_local_miss(self):
        (result,) = comparison([frame(), frame("registered", 3072, 50, psnr=45.0, receiver=37.99999)])
        self.assertEqual(result["time_only"], 20)
        self.assertEqual(result["ratio_if_qualified"], "")
        self.assertEqual(result["misses"], "receiver")

    def test_no_lower_target_substitution(self):
        original, lower = comparison(
            [frame(), frame(cap=1536, ms=400, edge=30.0), frame("followup", 3072, 60, edge=31.0)]
        )
        self.assertEqual(original["ratio_if_qualified"], "")
        self.assertEqual(lower["cycles_cap"], 1536)
        self.assertEqual(lower["ratio_if_qualified"], 6.667)

    def test_fastest_measured_passing_frame(self):
        result = list(
            comparison(
                [
                    frame(),
                    frame(cap=6144, ms=820, ssim=0.981),
                    frame(cap=3072, ms=500, ssim=0.9799999),
                    frame("registered", 3072, 100),
                    frame("shared", 8192, 300),
                    frame("original-registered", 3072, 12),
                ]
            )
        )
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["ratio_if_qualified"], 8.2)
        self.assertEqual(result[1]["misses"], "ssim")

    def test_no_comparison_without_an_independent_frame(self):
        self.assertFalse(list(comparison([frame("registered"), frame("shared")])))


if __name__ == "__main__":
    unittest.main()
