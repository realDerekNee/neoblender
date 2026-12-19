"""The display test can reject a claim, but it cannot certify a physical or timed result."""

import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "argv", ["product_score.py", "reports/renderer-core"]):
    from product_score import compare, gate, legacy_gate, require_historical


class QualityGate(unittest.TestCase):
    def setUp(self):
        self.target = {
            "psnr": "51.9",
            "edge_db": "44.1",
            "ssim": "0.996",
            "outliers": "0",
        }

    def test_isolated_artifacts_do_not_get_a_free_pass(self):
        bad = dict(self.target, outliers=1000)
        self.assertTrue(legacy_gate(bad, self.target))
        self.assertFalse(gate(bad, self.target))
        self.assertTrue(gate(self.target, self.target))
        self.assertTrue(gate(self.target, bad))
        for v in ["-1", "0.1", None, "nan", "inf"]:
            self.assertFalse(gate(dict(self.target, outliers=v), self.target))
        self.assertFalse(gate(self.target, {}))

    def test_bad_or_missing_display_metrics(self):
        for key in ("psnr", "ssim", "edge_db"):
            for v in ("nan", "inf", 0, "bad"):
                with self.subTest(field=key, value=v):
                    self.assertFalse(gate({**self.target, key: v}, self.target))

    def test_old_evaluator_refuses_new_speed_tables_before_io(self):
        for name in (
            "round33",
            "round37",
            "round051",
            "round51",
            "round999",
            "../round32",
        ):
            with self.assertRaisesRegex(ValueError, "matched"):
                compare(name, {}, "")
        for name in ("round13", "round32", "round36"):
            require_historical(name)


if __name__ == "__main__":
    unittest.main()
