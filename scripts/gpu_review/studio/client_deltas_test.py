"""Synthetic counters only. Never poll the host or submit GPU work."""
import json
from pathlib import Path
import tempfile
import unittest

from client_deltas import intervals, deltas


def sample(t, pairs, pid=173, client=130, registry=55):
    return dict(kind="sample", pid=11, registry=registry, utilization=100,
                begin=dict(uptime_ns=t), end=dict(uptime_ns=t+2),
                processes=[dict(name="WindowServer", pid=pid, ppid=1, owner="other", group="desktop")],
                clients=[dict(pid=pid, creator="WindowServer", client_id=client, api="Metal",
                              accumulatedGPUTime=n, lastSubmittedTime=stamp, owner="other") for n, stamp in pairs])


class PidDeltas(unittest.TestCase):
    def test_duplicate_rows_and_reordering(self):
        a = sample(12, [(100, 8), (0, 0)])
        b = sample(32, [(0, 0), (121, 31)])
        row, = intervals(a, b)
        self.assertEqual(row["accumulatedGPUTime"], [100, 121])
        self.assertEqual(row["delta_gpu_raw"], 21)
        self.assertEqual(row["submissions_if_uptime_ns"], [31])
        self.assertEqual(row["slots"], [2, 2])

    def test_no_delta_on_churn_reset_or_missing(self):
        a = sample(10, [(22, 8), (2, 5)])
        for state, b in [("reset", sample(30, [(50, 30), (1, 5)])),
                         ("reset", sample(30, [(50, 4), (4, 5)])),
                         ("changed", sample(30, [(50, 30)])),
                         ("changed", sample(30, [(50, 30), (3, 12)], client=131)),
                         ("registry_changed", sample(30, [(50, 30), (3, 12)], registry=777)),
                         ("missing", sample(30, [(None, 30), (3, 12)])),
                         ("gone", sample(30, []))]:
            row, = intervals(a, b)
            self.assertEqual(row["state"], state)
            self.assertIsNone(row["delta_gpu_raw"])
        old, new = intervals(a, sample(30, [(1, 9)], pid=174))
        self.assertEqual([old["state"], new["state"]], ["gone", "new"])
        self.assertEqual(new["submissions_if_uptime_ns"], [])

    def test_no_cross_gap_and_late_pid(self):
        rows = [sample(0, [(2, 2)]), dict(kind="gap"), sample(30, [(10, 30)]),
                dict(kind="mark"), sample(50, [(15, 30)])]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clients.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in rows))
            item, = deltas(path, 173)
        self.assertEqual(item["owner"], "worker")
        self.assertEqual(item["delta_gpu_raw"], 5)
        self.assertEqual(item["submissions_if_uptime_ns"], [])


if __name__ == "__main__":
    unittest.main()
