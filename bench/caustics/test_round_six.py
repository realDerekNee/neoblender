"""CPU-only checks for the R6 reporting and serial admission path."""
import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import run
import glass
from glass_six import idle_filter, scheduler_tick, untimed_film
from product_six import product_ref
from round_six import criteria, focus_widths, passing, qualified_ms, widths


class RoundSix(unittest.TestCase):
    def test_eligibility_uses_cycles_and_does_not_round_deltas(self):
        target = dict.fromkeys(criteria, 1.0)
        q = {**target, "ssim": 1.00002}
        self.assertEqual(passing(q, [target]), [target])
        for k in criteria:
            self.assertFalse(passing({**q, k: 1. - 1.e-12}, [target]))

    def test_faster_expensive_tier_cannot_be_ignored(self):
        c = dict.fromkeys(criteria, 1.)
        target = dict(c, first_ms=75.)
        better = dict(c, receiver=2., first_ms=71.)
        cheaper = dict(c, subject=.99, first_ms=18.)
        self.assertEqual(qualified_ms(target, [target, better, cheaper]), 71.)

    def test_crop_keeps_all_positions(self):
        y, x = np.ogrid[:1080, :1920]
        c = np.exp(-((y - 876 - .47 * (x - 1134)) / 19.) ** 2)
        scene = np.repeat(c[:, :, None], 3, axis=2)
        full = widths(scene)
        small = widths(scene[675:, :1320], 675)
        self.assertEqual(full, small)
        self.assertEqual({k:v for k,v in full.items() if k[0]>=1249}, focus_widths(scene[810:,1215:1305]))
        self.assertEqual(len([x for x, _ in small if x >= 1249]), 18)

    def test_only_completed_matching_product_references_are_admitted(self):
        with TemporaryDirectory(dir=".") as d:
            cy = Path(d)
            image = cy / "full.png"
            image.touch()
            self.assertIsNone(product_ref(cy, "whisky", 640))
            r = dict(w=640, h=360, scene="whisky", device="metal", seed=117, stage="full",
                     clamp=0., glossy=0., glossy_bounces=8, max_bounces=12, diffuse_bounces=4,
                     transmission_bounces=12, offset=0, count=8192, spp=8192, denoise=False,
                     persistent_warmup=False, threshold=0.)
            meta = cy / "full.json"
            meta.write_text(json.dumps(r))
            self.assertEqual(product_ref(cy, "whisky", 640), image)
            for key, bad in [("glossy_bounces", 4), ("clamp", 10), ("glossy", .5), ("seed", 42),
                             ("count", 2048), ("threshold", .01), ("denoise", True)]:
                meta.write_text(json.dumps({**r, key: bad}))
                with self.assertRaises(AssertionError):
                    product_ref(cy, "whisky", 640)

    def test_retired_cycles_cases_cannot_reach_the_queue(self):
        with TemporaryDirectory(dir=".") as d, patch.object(glass, "base", Path(d)), patch.object(run,"guarded") as launch:
            for args in [("whisky",1920,"band2"), ("whisky",640,"full"), ("ring",1920,"tier4608","0.010x256")]:
                with self.assertRaisesRegex(ValueError, "Retired Metal"):
                    glass.cy(*args)
            launch.assert_not_called()

    def test_untimed_capture_never_handles_an_adaptive_or_neo_job(self):
        for args in [[run.blender, "tier1536", "0.010"], ["gpu_bench", "full", "0"]]:
            with self.assertRaises(AssertionError):
                untimed_film(Path("unused"), args, NB_BENCH_TIMEOUT_S=1000)

    def test_final_round_does_not_enter_fifo_twice(self):
        @contextlib.contextmanager
        def ticket(cmd):
            yield

        with patch.object(run.quiet, "gpu_lock", ticket):
            worker=run.GpuRounds()
            worker.single_round=True
            worker.before(["gpu_bench"])
            worker.release()
            with self.assertRaises(SystemExit):
                worker.before(["gpu_bench"])
            self.assertEqual(worker.number,1)

    def test_sleep_tick_retries_under_original_deadline(self):
        now = [0]
        events = []

        @contextlib.contextmanager
        def ticket(cmd):
            events.append("in")
            yield
            events.append("out")

        def tick(args, *, serial):
            self.assertTrue(serial)
            self.assertFalse(run._worker.idle_tick)
            now[0] += 120
            run._worker.idle_tick = True
            return 75

        with (
            patch.object(run.quiet, "gpu_lock", ticket),
            patch.object(run.quiet, "main", tick),
            patch.object(run.time, "monotonic", lambda: now[0]),
            patch.object(run, "_worker", run.GpuRounds()),
        ):
            for _ in range(3):
                self.assertEqual(run._worker.render(["gpu_bench", "1920"]), 75)
            run._worker.release()
        self.assertEqual(events, ["in", "out", "in", "out"])

    def test_sleeping_scheduler_tick_is_bounded_from_start(self):
        s = ("stamp", "SN", "0:59.99")
        self.assertTrue(scheduler_tick(s, ("stamp", "SN", "1:00.00")))
        for now in (("stamp", "SN", "1:00.01"), ("stamp", "R", "1:00.00"),
                    ("other", "SN", "1:00.00"), ("stamp", "SN", "invalid"), None):
            self.assertFalse(scheduler_tick(s, now))

    def test_activity_in_queue_and_in_timing_are_different(self):
        state = {"1": ("started", "S", 11)}
        def contenders(*args):
            return [(k, "Blender") for k in state]
        with (
            patch.object(run.quiet, "competing", contenders),
            patch("glass_six.time.sleep"),
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
            idle_filter(state.get),
        ):
            state["1"] = ("started", "S", 12)
            self.assertFalse(run.quiet.competing())
            self.assertFalse(run.quiet.competing(object(), {}))
            state["1"] = ("started", "S", 13)
            self.assertEqual(run.quiet.competing(object(), {}), [("1", "Blender")])
            state["1"] = ("reused pid", "S", 13)
            state["2"] = None
            self.assertEqual(len(run.quiet.competing()), 2)
