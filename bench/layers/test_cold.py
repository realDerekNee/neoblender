"""No GPU or Blender required for the cold-frame protocol checks."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from argparse import Namespace
from cold import share_inputs, plan_samples, run_trial, product_limits
from cold_times import laps
from cycles_budget import estimate, measure
from film_lease import earlier, remaining
from quality import times


class ColdFrame(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.dest = self.root / "neo-42"
        self.dest.mkdir()

    def test_r6_is_explicit_and_preserves_source(self):
        src = dict(bounces=[5, 5, 12], blur=1., clamp=[0., 10.], width=1.5, ao_distance=5.)
        before = json.dumps(src)
        actual = product_limits(src)
        self.assertEqual(json.dumps(src), before)
        self.assertEqual(actual, dict(bounces=[5, 8, 12], blur=0., clamp=[0., 0.], width=1.5, ao_distance=5.))

    def test_release_during_fifo_wait_yields_before_cooldown(self):
        import film_lease
        from contextlib import contextmanager

        events = []
        @contextmanager
        def ticket(*_):
            events.append("queued")
            try:
                yield "job", "label"
            finally:
                events.append("withdrawn")

        stamp = (self.root/"target"/"layers.released")
        def pause(seconds):
            if seconds:
                events.append(("slept", seconds))
        with (patch.object(film_lease, "ROOT", self.root),
              patch.object(film_lease, "queue_slot", ticket),
              patch.object(film_lease, "take_slot", return_value=0) as take,
              patch.object(film_lease, "remaining", side_effect=[0,31,30,0]),
              patch.object(film_lease.subprocess, "call", return_value=0),
              patch.object(film_lease.time, "sleep", side_effect=pause)):
            self.assertEqual(film_lease.main(["job"]), 0)
        self.assertEqual(take.call_count, 1)
        self.assertEqual(take.call_args.args[3], stamp)
        self.assertEqual(events, ["queued","withdrawn",("slept",30),"queued","withdrawn"])

    def test_shared_only_unlit_inputs(self):
        for name in ("geometry.bin", "scene.json", "layer.nbf", "emission0.bin", "node7.rgba", "time.json"):
            (self.root / name).write_bytes(b"abc")
        share_inputs(self.root, self.dest)
        self.assertEqual(sorted(f.name for f in self.dest.iterdir()), ["geometry.bin", "node7.rgba"])
        for path in self.dest.iterdir():
            self.assertTrue(os.path.samefile(path, self.root / path.name))
        with self.assertRaises(FileExistsError):
            share_inputs(self.root, self.dest)

    def test_laps_in_seconds_decode_and_repeated_upload(self):
        sample = "nb: decode scene 1299.535 ms\nhb: base AS        330.00 ms\nhb: base AS   70 ms"
        times = laps(sample)
        self.assertAlmostEqual(times["decode_scene"], 1.299535)
        self.assertAlmostEqual(times["base_AS"], .4)

    def test_sample_choice_from_completed_layers_not_progress(self):
        meta = dict(frame=155, metal_devices=["GPU"], blender="5.2", size=[960, 480],
                    adaptive=False, denoise=False, compositor=True, layers=["A", "B"],
                    samples=4, render_and_save_seconds=9, cold_seconds=10)
        (self.dest / "reference.json").write_text(json.dumps(meta))
        log = self.dest / "cycles.log"
        log.write_text("00.5 | Rendered 4 samples in 1 seconds\n   | Rendered 4 samples in 2 seconds\n")
        with self.assertRaises(ValueError):
            measure(self.dest)
        log.write_text(log.read_text() + "   | Rendered 4 samples in 2 seconds\n")
        row = measure(self.dest)
        self.assertEqual(row["tracing"], 4)
        older = dict(row, samples=6, tracing=5, seconds=40, full_clock=False)
        self.assertEqual(estimate(12, [older, row])["try_spp"], 8)
        self.assertEqual(estimate(2, [older, row])["try_spp"], 1)
        with self.assertRaises(ValueError):
            estimate(12, [row, row])

    def test_paired_budget_is_timing_only_with_separate_process_settings(self):
        plan = dict(estimated_setup=100, estimated_per_spp=.5)
        self.assertEqual(plan_samples(plan, 90), 1)
        self.assertEqual(plan_samples(plan, 420), 512)
        with self.assertRaises(ValueError):
            plan_samples(dict(plan, estimated_per_spp=0), 10)
        args = Namespace(out=self.dest, cycles=False, spp=16, seed=42)
        with patch("cold.run_frame", return_value=150) as frame:
            run_trial(args)
            frame.assert_called_once_with(args)
        (self.root/"neo-42.pair.json").write_text(json.dumps(plan))
        with patch("cold.run_frame", return_value=150) as frame:
            run_trial(args)
            self.assertEqual(frame.call_count, 2)
            baseline = frame.call_args.args[0]
            self.assertEqual((args.cycles, args.spp, args.out), (False, 16, self.dest))
            self.assertEqual((baseline.cycles, baseline.spp, baseline.seed), (True, 100, 42))
            self.assertEqual(baseline.out.name, "cycles-42")
        with patch("cold.run_frame", return_value=301) as frame:
            run_trial(args)
            frame.assert_called_once_with(args)

    def test_fifo_and_cooldown(self):
        pid = os.getpid()
        ours = self.root / f"{3:020d}-{pid}"
        for num in (1, 4):
            ticket = self.root / f"{num:020d}-{pid}"
            ticket.write_text(json.dumps(dict(pid=pid, waiter=pid)))
            self.assertEqual(earlier(self.root, ours), num < 3)
            ticket.unlink()
        first = self.root / f"{1:020d}-{pid}"
        first.write_text("{}")
        self.assertTrue(earlier(self.root, ours))
        with patch("film_lease.alive", return_value=False):
            self.assertFalse(earlier(self.root, ours))
        with patch("film_lease.time.time", return_value=first.stat().st_mtime):
            self.assertGreaterEqual(remaining(first), 30)

    def test_time_compares_different_sample_counts_and_checks_receipts(self):
        trial = dict(seed=42, samples=92, layers=["View"], cold_seconds=10, render_and_save_seconds=8)
        record = dict(seed=42, spp=16, capture=dict(job=dict(view_layer="View"),
                      seconds=4, other_render_pids=[]), trace_seconds=5, other_render_pids=[])
        cold = dict(engine="Neo", seed=42, spp=16, cold_seconds=11, layers=[record], assembly_seconds=1)
        (self.dest / "graph.json").write_text(json.dumps(dict(layers=[dict(enabled=False), dict(enabled=True)])))
        (self.dest / "1").mkdir()
        (self.dest / "1/time.json").write_text(json.dumps(record))

        def evaluate(settings, receipt):
            (self.dest / "cold.json").write_text(json.dumps(receipt))
            return list(times([trial, trial, settings], [self.dest], wall=True))[-1]
        result = evaluate(trial, cold)
        self.assertEqual(result["cycles_samples"], 92)
        self.assertFalse(result["within_five_percent"])
        self.assertTrue(evaluate(dict(trial, cold_seconds=11.05), cold)["within_five_percent"])
        self.assertEqual(result["other_seconds"], 1)
        self.assertAlmostEqual(result["cycles_over_budget"], -1/11)
        for kw in (dict(cold_seconds=9), dict(seed=43), dict(spp=92), dict(layers=[])):
            with self.assertRaises(ValueError):
                evaluate(trial, dict(cold, **kw))
        with self.assertRaises(ValueError):
            evaluate(dict(trial, cold_seconds=7), cold)
        record["trace_seconds"] -= 1
        with self.assertRaises(ValueError):
            evaluate(trial, cold)
