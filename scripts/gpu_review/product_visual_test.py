"""Offline checks on one-shot product diagnostics. No queue or hardware access."""
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import product_visual as visual
from plan import write


class OneShot(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.lease = dict(ticket="test", held=5, take=10, end=15, device=False, events=[], valid=False,
                          device_streak=0, limit_s=570, error=visual.CONTEST, competitors=[[12, "ffmpeg"]],
                          commands=[dict(rc=0, start=11, end=14, log="main.log")])

    def test_trace_soft_limit_is_visual_only_and_bounded_by_receipt(self):
        visual.trace_tiles([("65536", "61440", "193.8598")], 1, dict(hard_ms=250, peak_ms=193.85975))
        for tile, guard in [
                (("65536", "61440", "20.01"), {}),
                (("65536", "61440", "210"), dict(hard_ms=250, peak_ms=209)),
                (("65536", "61440", "250.0"), dict(hard_ms=250, peak_ms=250)),
                (("65536", "65537", "1"), dict(hard_ms=250, peak_ms=9))]:
            with self.assertRaises(ValueError):
                visual.trace_tiles([tile], 1, guard)

    def test_only_successful_ffmpeg_interference(self):
        visual.healthy(self.lease, True)
        for changed in [dict(limit_s=571), dict(held=570), dict(device=True), dict(events=["fault"]),
                        dict(competitors=[]), dict(competitors=[[1, "gpu_bench"]]), dict(device_streak=1),
                        dict(watchdog="main"), dict(interrupted=True), dict(observed_command_ms=100),
                        dict(commands=[]), dict(commands=[dict(rc=1)]), dict(diagnostic_error="lost")]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                visual.healthy(dict(self.lease, **changed), True)

    def test_changed_and_fault_logs(self):
        folder = self.root / "test"
        folder.mkdir()
        path = folder / "main.log"
        for text in ("ok", "NB_REVIEW_LIMIT", "NB_OIDN_LIMIT", "GPU Hang", "retrying"):
            path.write_text(text)
            write(folder / "lease.json", dict(self.lease, files={"main.log": visual.digest(path)}))
            if text == "ok":
                self.assertEqual(visual.receipt(folder, True), self.lease["commands"])
                path.write_text("changed")
            with self.assertRaises(ValueError):
                visual.receipt(folder, True)

    def test_stop_before_next_role_on_failed_display(self):
        # Existing roles may only be displayed. If even that fails there is
        # no fallback render, no candidate lease, and no retry.
        source = self.root / "original"
        out = self.root / "visual"
        out.mkdir()
        source.mkdir()
        old = source / "cycles.rgb"
        old.write_bytes(b"original")
        ctx = SimpleNamespace(label="phone_dark-000", temp=out / "365", pose={}, ref=None, shape=(1,1,3))
        row = dict(seed=365, order=["cycles"], images={"cycles": visual.digest(old)}, linear_files={})
        with patch.object(visual.compare, "read"), patch.object(visual.products, "space"), \
                patch.object(visual, "one_ticket", side_effect=RuntimeError("device")) as called, \
                self.assertRaisesRegex(RuntimeError, "device"):
            visual.complete(ctx, out, {"rows": [row]}, {}, {"cycles": old}, source)
        self.assertEqual(called.call_count, 1)
        self.assertEqual(called.call_args.args[5], "display")
        self.assertEqual(row["order"], ["cycles"])

    def test_no_suppression_of_queue_fault(self):
        class Failed:
            @contextmanager
            def take(self, label):
                raise RuntimeError("Stop all GPU work")
                yield

        ctx = SimpleNamespace(out=self.root, queue=Failed())
        with self.assertRaisesRegex(RuntimeError, "Stop all GPU work"):
            visual.one_ticket(ctx, None, {}, {}, "test", "native", lambda t: self.fail("executed"))

    def test_single_neo_frame_and_unchanged_camera(self):
        _, job = visual.products.jobs("phone_dark")
        ctx = visual.products.ProductFrame(job, 0, self.root, self.root, None, visual.BLENDER, self.root)
        ctx.w, ctx.h = job["size"]
        ctx.sampling = dict(use_adaptive_sampling=True, adaptive_threshold=.01, adaptive_min_samples=0,
                            samples=job["cycles"], film_exposure=1.)
        ctx.env.update(visual.compare.PACED, NB_REVIEW_GUARD_MS="100")
        for role in ("main", "candidate"):
            args, env = visual.neo_command(ctx, role, Path("binary"), 365, 1)
            self.assertEqual(args[3:7], [1280, 720, 256, 1])
            self.assertEqual((env["SEED"], env["NB_CORE_PACED"], env["NB_REVIEW_GUARD_MS"]), ("365", "1", "100"))
            self.assertEqual(env["BENCH_REQUIRE_GPU"], "1")
            self.assertEqual(env["DENOISE"], "1")
            self.assertEqual(env.get("NB_UNIFORM_CAMERA"), "1" if role == "candidate" else None)


if __name__ == "__main__":
    unittest.main()
