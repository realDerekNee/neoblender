import unittest
from unittest.mock import patch
from pathlib import Path

from compare import MINIMUM, build, serial_receipt, summary


class GuardTests(unittest.TestCase):
    @patch("compare.subprocess.run")
    @patch("compare.shutil.disk_usage")
    def test_no_build_below_floor(self, usage, run):
        usage.return_value.free = MINIMUM - 1
        with self.assertRaisesRegex(ValueError, "25 GB"):
            build(Path("."), Path("target"), False)
        run.assert_not_called()

    def test_each_frame_must_report_bounded_trace(self):
        line = "nb: trace tiles=9 path_cap=65536 final_cap=65536 max_paths=65000 max_ms=5.1 floor=65536\n"
        self.assertEqual(serial_receipt(line * 3), 5.1)
        for invalid in ("", line.replace("5.1", "20.1"), line.replace("65000", "65537")):
            with self.assertRaises(ValueError):
                serial_receipt(line * 2 + invalid)

    def test_missing_seed_or_failed_gate_withholds_speedup(self):
        rows = [dict(seed=i, warm_ms=dict(cycles=80, main=50, candidate=25),
                     gates=dict(candidate_vs_main=dict(passed=True))) for i in [3, 5]]
        self.assertEqual(summary(rows, [3, 5])["speedup"]["main"], 2)
        self.assertEqual(summary(rows, [3, 5, 7]), {"status": "incomplete"})
        rows[-1]["gates"]["candidate_vs_main"]["passed"] = False
        self.assertEqual(summary(rows, [3, 5]), {"status": "quality_failed"})


if __name__ == "__main__":
    unittest.main()
