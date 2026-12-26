"""Offline AGX fixtures only. No GPU access, process inventory, or FIFO."""
import json
from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import patch

import clients as c


PS = b"""1 0 /sbin/launchd
10 1 /private/home/owner/monitor
20 10 /private/jobs/blas-probe
21 20 /private/jobs/worker
22 10 /private/tools/ffmpeg
30 1 /Applications/Google Chrome.app/Contents/MacOS/Google Chrome
31 30 /private/Google Chrome Helper (GPU)
32 1 /System/WindowServer
33 1 /Xcode/usr/bin/swift-frontend
34 1 /private/desktop
35 1 /private/other-app
36 1 /private/other-process
"""


def fixture(gpu=12, last=100, pid=21, uid=321):
    return dict(IORegistryEntryID=uid, IOUserClientCreator=f"pid {pid}, /private/home/worker --token=SECRET",
                AppUsage=[dict(API="Metal", accumulatedGPUTime=gpu, lastSubmittedTime=last,
                               privateField="SECRET")])


def registry(*rows):
    return plistlib.dumps([dict(IORegistryEntryID=98, PerformanceStatistics={"Device Utilization %": 24},
                                IORegistryEntryChildren=list(rows))])


def snapshot(*rows, previous=None, worker=None):
    with patch.object(c, "_read", side_effect=[registry(*rows), PS]):
        return c.snapshot(10, worker, previous)


class PassiveClients(unittest.TestCase):
    def test_keep_clients_and_watched_names_without_paths_or_arguments(self):
        row = snapshot(fixture(), fixture(pid=35, uid=352), fixture(pid=37, uid=353), worker=20)
        text = json.dumps(row)
        for needle in ("/private", "SECRET", "token", "other-process", "privateField"):
            self.assertNotIn(needle, text)
        self.assertEqual(row["utilization"], 24)
        self.assertEqual([x["owner"] for x in row["clients"]], ["worker", "other", "unknown"])
        self.assertEqual(row["clients"][0]["creator"], "worker")
        self.assertEqual(row["clients"][0]["lastSubmittedTime"], 100)
        table = {x["pid"]: x for x in row["processes"]}
        self.assertEqual(table[10]["owner"], "self")
        self.assertEqual(table[22]["owner"], "own")
        self.assertEqual(table[31]["ppid"], 30)
        self.assertEqual(table[31]["name"], "Google Chrome Helper (GPU)")
        self.assertEqual([table[p]["group"] for p in (22, 30, 31, 32, 33, 34)],
                         ["ffmpeg", "chrome", "chrome", "desktop", "swift", "desktop"])

    def test_only_matched_entries_have_deltas(self):
        old = snapshot(fixture())
        self.assertIsNone(old["clients"][0]["delta_gpu_raw"])
        normal = snapshot(fixture(gpu=19, last=100), previous=old)["clients"][0]
        self.assertEqual(normal["delta_gpu_raw"], 7)
        self.assertFalse(normal["submitted"])
        for inputs, state in (([fixture(uid=333)], "new"), ([fixture(pid=44)], "new"),
                              ([fixture(gpu=1)], "reset"), ([fixture(last=1)], "reset"),
                              ([fixture(), fixture()], "ambiguous")):
            row = snapshot(*inputs, previous=old)
            for item in row["clients"]:
                self.assertEqual(item["state"], state)
                self.assertIsNone(item["delta_gpu_raw"])

    def test_clock_brackets_and_unknown_creator(self):
        obj = fixture()
        obj["IOUserClientCreator"] = "malformed creator /private/SECRET"
        a = snapshot(obj)
        self.assertIsNone(a["clients"][0]["pid"])
        self.assertNotIn("SECRET", json.dumps(a))
        self.assertLessEqual(a["begin"]["monotonic_ns"], a["end"]["monotonic_ns"])
        self.assertLessEqual(a["end"]["perf_counter_ns"], a["ps_end"]["perf_counter_ns"])
        a["begin"].update(uptime_ns=101, monotonic_raw_ns=20000, mach_ticks=1, time_ns=30000)
        obj["AppUsage"][0]["lastSubmittedTime"] = 111
        b = snapshot(obj)
        b["end"].update(uptime_ns=120, monotonic_raw_ns=20020, mach_ticks=3, time_ns=30020)
        c.changes(b, a)
        self.assertTrue(b["clients"][0]["submitted"])
        self.assertEqual(b["clients"][0]["submission_clocks"], ["uptime_ns"])

    def test_posthoc_worker_and_markers(self):
        def read(argv):
            self.assertIn(argv, (c.PS, c.IOREG))
            return PS if argv == c.PS else registry(fixture())
        with tempfile.TemporaryDirectory() as tmp, patch.object(c, "_read", read), patch.object(c.os, "getpid", return_value=10):
            path = Path(tmp) / "clients.jsonl"
            with c.Monitor(path, .12) as monitor:
                monitor.worker(20)
                monitor.mark("probe.12")
                with self.assertRaises(ValueError):
                    monitor.mark("/private/home")
            monitor.stop()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[0]["kind"], "start")
            self.assertEqual(rows[1]["clients"][0]["owner"], "own")
            self.assertEqual(rows[-2]["clients"][0]["owner"], "worker")
            self.assertEqual(rows[-1]["kind"], "stop")
            self.assertGreaterEqual(rows[-1]["samples"], 2)
            self.assertEqual(rows[-1]["gaps"], 0)
            self.assertTrue(all(x["clients"][0]["owner"] == "worker" for x in c.attributed(path, 20)))
            with self.assertRaises(FileExistsError):
                c.Monitor(path).start()

    def test_no_silent_baseline_failure_or_cross_gap_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clients.jsonl"
            with patch.object(c, "_read", side_effect=OSError("/private/SECRET")):
                with self.assertRaisesRegex(RuntimeError, "baseline"):
                    with c.Monitor(path):
                        self.fail("worker must not start")
            self.assertNotIn("SECRET", path.read_text())
            path = Path(tmp) / "gap.jsonl"
            with patch.object(c, "_read", side_effect=[registry(fixture()), PS, OSError("SECRET"),
                                                       registry(fixture(gpu=900)), PS]):
                monitor = c.Monitor(path).start()
                monitor._poll()
                monitor.stop()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(rows[-1]["gaps"], 1)
            self.assertIsNone(rows[-2]["clients"][0]["delta_gpu_raw"])
            self.assertNotIn("SECRET", path.read_text())


if __name__ == "__main__":
    unittest.main()
