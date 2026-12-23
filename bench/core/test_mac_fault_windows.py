"""Conservative timestamp comparisons. No macOS log access or render required."""

import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path

from mac_fault_windows import audit, events, intervals, measured_ranges


class RecoveryTest(unittest.TestCase):
    def test_malformed_query_must_not_certify_a_measurement(self):
        with self.assertRaises(ValueError):
            events(dt.datetime.now(), dt.datetime.now(), reader=lambda *a, **k: "")

    def test_long_wait_between_leases_is_skipped(self):
        t = dt.datetime(2026, 12, 19, 8, 0, 0)

        def at(sec):
            return t + dt.timedelta(seconds=sec)

        self.assertEqual(
            list(measured_ranges([
                ("end", at(3600), at(3605)),
                ("first", at(0), at(5)),
                ("nested", at(2), at(3)),
                ("next", at(6), at(9)),
            ])),
            [(t, at(9)), (at(3600), at(3605))],
        )
        with self.assertRaises(ValueError):
            list(measured_ranges([]))

    def test_stopped_queue_still_requires_a_log_for_every_receipt(self):
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            (path / "pending.log").write_text("waiting")
            with self.assertRaises(ValueError):
                list(intervals(path))
            self.assertEqual(list(intervals(path, receipts_only=True)), [])
            (path / "finished.jsonl").touch()
            with self.assertRaises(FileNotFoundError):
                list(intervals(path, receipts_only=True))

    def test_only_last_lease_counts_and_end_is_inclusive(self):
        stamp = "2026-12-19"
        with tempfile.TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp)
            for name in ("img", "scene_cyclecontrol"):
                (path / f"{name}.log").write_text(
                    f"clear / flock + PID 2 {stamp}T07:00:00\nDISCARD\n"
                    f"renderer-core / FIFO 3 {stamp}T07:01:10\n"
                )
            (path / "cycles_check").mkdir()
            for file in (path / "img.jsonl", path / "cycles_check" / "scene.json"):
                file.touch()
                t = dt.datetime.fromisoformat(stamp + "T07:01:11").timestamp()
                os.utime(file, (t, t))

            def inspect(fault_time):
                def records(*_args, **_kw):
                    return (
                        "Timestamp  Ty Process\n"
                        f"{stamp} 07:01:10.100 Df log[123:45] [com.apple.log:] log run "
                        "noninteractively, args: IOGPUCommandBufferCallbackError\n"
                        f"{stamp} {fault_time} E WindowServer IOGPUCommandBufferCallbackErrorHang\n"
                        f"{stamp} {fault_time} E Blender IOGPUCommandBufferCallbackErrorInnocentVictim\n"
                    )

                return audit(path, reader=records)

            self.assertFalse(inspect("07:00:01.002"))
            self.assertFalse(inspect("07:01:11.001"))
            self.assertEqual(inspect("07:01:11.000"), ["img", "scene_cyclecontrol"])
            self.assertIn("11.000000,1\n", (path / "recoveries.csv").read_text())


if __name__ == "__main__":
    unittest.main()
