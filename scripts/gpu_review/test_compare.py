import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

from compare import (ENGINES, MINIMUM, build, main_checks, neo_receipt, preflight,
                     process_ms, sequence, serial_receipt, summary)


class GuardTests(unittest.TestCase):
    def test_worker_cache_never_reaches_the_next_renderer(self):
        from tempfile import TemporaryDirectory
        from compare import worker_home
        original = {"HOME": "original"}
        ctx = SimpleNamespace(env=original)
        with TemporaryDirectory() as tmp:
            with self.assertRaises(RuntimeError), worker_home(ctx, Path(tmp) / "main"):
                self.assertEqual(ctx.env["NB_CACHE_DIR"], str(Path(tmp) / "main"))
                raise RuntimeError("stop")
        self.assertIs(ctx.env, original)
        self.assertNotIn("NB_CACHE_DIR", original)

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

    def test_adaptive_preflight_and_detail_review(self):
        jobs = {job["id"]: job for job in sequence()["development"]}
        self.assertEqual(preflight(jobs["speaker_light"])["status"], "blocked")
        self.assertEqual(preflight(dict(jobs["speaker_light"], cycles=80))["status"], "blocked")
        phone = preflight(jobs["phone_dark"])
        self.assertLess(phone["pilot"], phone["cap"])
        self.assertEqual(phone["pilot"], 80)
        self.assertIn("manual detail inspection at 200%", preflight(jobs["perfume_glass"])["review_required"])

    def test_main_needs_first_check_in_every_frame(self):
        first = "hb: adaptive after   80 spp:  98.4% of pixels still active\n"
        later = first.replace("80 spp", "96 spp")
        end = "nb: trace tiles=5\n"
        frame = first + later + end
        self.assertEqual(main_checks(frame * 3, 80)[2]["active_pct"], 98.4)
        with self.assertRaisesRegex(ValueError, "first adaptive"):
            main_checks(first + frame + later + end + frame, 80)

    def test_worker_wall_time_excludes_queue_wait(self):
        def ticket(tags):
            return SimpleNamespace(meta=dict(queued=0, commands=[
                dict(log=t + ".log", start=100, end=103) for t in tags]))
        self.assertEqual(process_ms(ticket(["cycles", "native", "main"]), ticket(["display"])),
                         dict(cycles=3000, main=3000, candidate=3000, display=3000))

    def test_phase_receipts_do_not_guess_missing_samples(self):
        result = dict(device="metal", denoiser="oidn-quality-metal", first_trace_ms=32)
        row = neo_receipt(result, dict(trace=[8, 9]), dict(samples=256), None, [])
        self.assertEqual(row["trace_ms"], [32, 8, 9])
        for field in ("denoise_ms", "devices", "actual_mean_spp"):
            self.assertIsNone(row[field])

    def test_no_automatic_speed_claim_even_when_all_checks_succeed(self):
        rows = [dict(seed=i, raw_ms={k: [100 + i, 20, 30] for k in ENGINES},
                     warm_ms={k: 25 for k in ENGINES}, process_ms={k: 200 for k in (*ENGINES, "display")},
                     gates=dict(candidate_vs_main=dict(passed=True))) for i in [3, 5]]
        result = summary(rows, [3, 5])
        self.assertEqual(result["status"], "pending_review")
        self.assertNotIn("speedup", result)
        self.assertEqual(result["first_frame_median_ms"]["main"], 104)
        self.assertEqual(result["warm_median_ms"]["main"], 25)
        self.assertEqual(summary(rows, [3, 5, 7]), {"status": "incomplete"})
        rows[-1]["gates"]["candidate_vs_main"]["passed"] = False
        self.assertEqual(summary(rows, [3, 5])["status"], "quality_failed")


if __name__ == "__main__":
    unittest.main()
