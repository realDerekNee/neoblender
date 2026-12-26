"""Offline product tests. No Blender process, compilation or hardware ticket."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import products


GPU = ["Apple M5 Max (GPU - 40 cores)"]
LOG = """NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple M5 Max registry=987
NB_SCENE_EFFECTIVE 0.0,10.0,1.0,12,4,4,12,0,8
{"frame":0.0,"first_ms":567.8,"glass_samples":0}
NB_REVIEW_COMMANDS count=123 peak_ms=4.251 submitted=123
"""


class ProductTests(unittest.TestCase):
    def test_original_and_timed_plans_stay_separate(self):
        for name, cap, runs in (("phone_dark", 256, 3), ("speaker_light", 128, 6), ("perfume_glass", 128, 3)):
            original, timed = products.jobs(name)
            self.assertEqual(timed["size"], [1280, 720])
            self.assertEqual((timed["cycles"], len(timed["seeds"])), (cap, runs))
            self.assertEqual(products.compare.preflight(timed)["pilot"], 80)
            self.assertGreater(cap, 80)
            samples = products.progression(timed, 1)
            self.assertEqual(sum(row[3] for row in samples), 4 * cap)
            self.assertFalse(set(timed["seeds"]).intersection(row[0] for row in samples))
            if name == "speaker_light":
                self.assertEqual(original["cycles"], 32)
                self.assertEqual(products.progression(original, 1), samples)
            if name == "perfume_glass":
                self.assertEqual(original["size"], [1920, 1080])
                self.assertEqual(timed["seeds"], [365, 2027, 7919])

    def test_perfume_full_crop_bounds_are_rounded_outwards(self):
        boxes = products.perfume_boxes(*products.jobs("perfume_glass"))
        self.assertEqual(len(boxes), 20)
        self.assertIn(["Right rim", 700, 276, 86, 214], boxes)
        self.assertIn(["Bottle interior", 590, 354, 114, 132], boxes)
        self.assertIn(["Reflection", 494, 516, 292, 204], boxes)
        for _, x, y, w, h in boxes:
            self.assertTrue(0 <= x < x+w <= 1280 and 0 <= y < y+h <= 720)

    def test_process_guard_requires_full_coverage(self):
        receipt = products.command_receipt(LOG, GPU)
        self.assertEqual(receipt["count"], receipt["submitted"])
        self.assertEqual(receipt["peak_ms"], 4.251)
        for bad in (LOG + LOG, LOG + "NB_REVIEW_LIMIT", LOG + "NB_OIDN_LIMIT",
                    LOG.replace("rt=1", "rt=0"), LOG.replace("4.251", "100.0"),
                    LOG.replace("registry=987", ""), LOG.replace("submitted=123", "submitted=124"),
                    LOG.replace("M5", "M4"), LOG.replace('"frame":0', '"frame":1')):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                products.command_receipt(bad, GPU)
        with self.assertRaises(ValueError):
            products.command_receipt(LOG, GPU * 2)

    def test_registry_must_stay_fixed_across_both_neo_arms_and_seeds(self):
        frame = object.__new__(products.ProductFrame)
        frame.guard(LOG, GPU)
        with self.assertRaisesRegex(ValueError, "device changed"):
            frame.guard(LOG.replace("registry=987", "registry=123"), GPU)

    @patch("products.shutil.disk_usage")
    def test_low_space_cancels_active_worker_at_next_poll(self, usage):
        proc = Mock()
        monitor = products.DiskWatch(Path("."))
        usage.return_value.free = products.FLOOR
        monitor.attach("main", 11)
        usage.return_value.free -= 1
        with self.assertRaisesRegex(ValueError, "4 GB"):
            monitor.wait(proc, .75)
        proc.wait.assert_not_called()

    @patch("products.write")
    @patch("products.digest", return_value="sha")
    @patch.object(Path, "is_file", return_value=True)
    @patch.object(Path, "unlink")
    def test_linear_retention_only_releases_verified_later_films(self, unlink, is_file, digest, write):
        job = products.jobs("phone_dark")[1]
        row = dict(seed=365, images=dict(cycles="sha", main="sha", candidate="sha"))
        result = dict(rows=[row])
        products.retain_films(products.HERE, result, job, row, True)
        unlink.assert_not_called()
        self.assertEqual(len(row["linear_files"]), 3)
        row["images"]["candidate"] = "changed"
        with self.assertRaises(ValueError):
            products.retain_films(products.HERE, result, job, row, False)
        unlink.assert_not_called()
        row["images"]["candidate"] = "sha"
        products.retain_films(products.HERE, result, job, row, False)
        self.assertEqual(unlink.call_count, 3)
        self.assertIsNone(row["linear_files"])
        self.assertEqual(row["images"], row["png_sha256"])

    @patch("products.space")
    @patch("products.write")
    @patch("products.compare.studio_fifo")
    @patch("products.run_scene", side_effect=RuntimeError("GPU error"))
    @patch.object(Path, "mkdir")
    def test_error_is_retained_without_retry(self, mkdir, run, queue, write, space):
        with patch("sys.argv", ["products.py", "--artifacts", "/ci", "--scene", "Phone", "--out", "/new"]):
            self.assertEqual(products.main(), 1)
        run.assert_called_once()
        report = write.call_args.args[1]
        self.assertEqual((report["scene"], report["status"]), ("phone_dark", "incomplete"))
        self.assertIn("GPU error", report["error"])

    def test_live_monitor_cleared_even_if_worker_fails(self):
        from contextlib import nullcontext
        ticket = SimpleNamespace(memory=None, path=Path("."))
        queue = products.ProductQueue(SimpleNamespace(take=lambda _: nullcontext(ticket)))
        with self.assertRaisesRegex(RuntimeError, "worker"):
            with queue.take("fake") as active:
                self.assertIsInstance(active.memory, products.DiskWatch)
                raise RuntimeError("worker")
        self.assertIsNone(ticket.memory)


if __name__ == "__main__":
    unittest.main()
