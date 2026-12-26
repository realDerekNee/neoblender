"""Offline checks for the one-frame Studio project runner. No Blender, GPU or FIFO access."""
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import project_stills as s


class ProjectStills(unittest.TestCase):
    def test_receipt_uses_the_exact_registered_product_band(self):
        for name in ("perfume_glass", "speaker_light", "phone_dark"):
            meta = dict(self.meta, ticket=name + "-000-1-cycles")
            cmd, = meta["commands"]
            cmd["flags"] = s.product_flags(name)
            s.completed(meta, True)
            cmd["flags"]["NB_CORE_TRACE_PATHS"] = "65536" if name != "phone_dark" else "32768"
            with self.assertRaisesRegex(ValueError, "safety"):
                s.completed(meta, True)

    def test_candidate_window_is_contiguous_and_outside_ticket(self):
        sample = iter([99, 9, 8, 100, 35, 18, 22, 1, 10, 32, 77])
        with patch.object(s.time, "sleep") as wait, patch.object(s.p, "check_space") as space:
            self.assertEqual(s.before_native(self.root, sample.__next__), [99, 9, 8, 100, 35, 18, 22, 1, 10, 32])
        self.assertEqual(wait.call_count, 9)
        self.assertEqual(space.call_count, 10)
        self.assertEqual(next(sample), 77)

    def test_busy_timeout_never_admits_candidate(self):
        with patch.object(s.time, "monotonic", side_effect=(0, 0, 1, 2)), patch.object(s.time, "sleep"):
            with self.assertRaisesRegex(TimeoutError, "no ticket"):
                s.before_native(self.root, lambda: 100, 2)
        self.assertEqual(s.data(self.root / "busy.json"), dict(load_pct=[100, 100], ticket_requested=False))

    def test_unclaimed_candidate_does_not_blame_previous_export(self):
        s.write(self.root / "busy.json", dict(load_pct=[100] * 10, ticket_requested=False))
        stop = s.stopped(self.root, TimeoutError("no ticket requested"))
        self.assertEqual(stop["kind"], "busy_before_launch")
        self.assertFalse(stop["ticket_requested"])
        self.assertNotIn("ticket", stop)

    def test_first_launch_requires_no_previous_candidate_ticket(self):
        q = object.__new__(s.UnissuedQueue)
        q.out = self.root
        (self.root / "tickets/spring-000-1-candidate").mkdir()
        with self.assertRaisesRegex(ValueError, "already claimed"):
            q.opening()

    def test_unissued_checks_device_and_real_client_deltas(self):
        first = (13, {11: 30, 72: 50})
        self.assertTrue(s.quiet_pair(first, (20, {11: 45, 72: 60}), 100))
        for second in [(26, {11: 30, 72: 50}), (10, {11: 29, 72: 51}),
                       (0, {11: 40}), (1, {11: 45, 72: 61}), (10, {11: 30, 72: 51, 13: 1})]:
            self.assertFalse(s.quiet_pair(first, second, 100))

    def test_scene_queue_opens_real_monitor_with_supported_interval(self):
        @contextmanager
        def lease(_):
            yield SimpleNamespace(path=self.path, meta=self.meta)

        q = object.__new__(s.SceneQueue)
        q.report, q.out = dict(phase="capture"), self.root
        with patch.object(q, "opening", return_value=[10] * 6), patch.object(s, "load_percent", return_value=10), \
             patch.object(s.p.CheckedQueue, "take", side_effect=lease), \
             patch.object(s.Monitor, "__enter__", autospec=True) as enter, patch.object(s.Monitor, "__exit__", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "would launch"):
                with q.take("spring-000-1-candidate"):
                    self.assertTrue(.1 <= enter.call_args.args[0].interval <= .2)
                    raise RuntimeError("would launch")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.path = self.root / "tickets/spring-000-1-cycles"
        self.path.mkdir(parents=True)
        self.meta = dict(ticket=self.path.name, device=False, events=[], device_streak=0,
                         held=6, limit_s=570, take=11, end=17, valid=False, competitors=[[77, "ffmpeg"]],
                         error="empty or contested ticket",
                         commands=[dict(log="cycles.log", flags=dict(s.FLAGS), rc=0, start=12, end=16)])
        (self.path / "cycles.log").write_text("valid film")
        self.meta["files"] = {"cycles.log": s.digest(self.path / "cycles.log")}
        self.store()

    def store(self):
        s.write(self.path / "lease.json", self.meta)

    def test_capture_alone_can_keep_a_contested_film(self):
        def call(*args):
            raise ValueError(s.CONTEST)

        ticket = SimpleNamespace(path=self.path, meta=self.meta, call=call)
        @contextmanager
        def take(*_):
            yield ticket
            raise ValueError("empty or contested ticket")

        def command(*args):
            self.meta["commands"] = [cmd]
            return call(*args)

        cmd, = self.meta["commands"]
        ticket.call = command
        queue = object.__new__(s.SceneQueue)
        queue.out = self.root
        with patch.object(s.p.CheckedQueue, "take", take), patch.object(s, "load_percent", return_value=5), \
                patch.object(s.Monitor, "__enter__", autospec=True), patch.object(s.Monitor, "__exit__", return_value=False):
            for phase in ("capture", "timing"):
                queue.report = dict(phase=phase, tickets={})
                ticket.meta["commands"] = []
                if phase == "capture":
                    with queue.take(self.path.name) as worker:
                        self.assertEqual(worker.call("cycles", [], {}), "valid film")
                        with self.assertRaisesRegex(ValueError, "one worker"):
                            worker.call("cycles", [], {})
                    self.assertTrue(queue.report["tickets"][self.path.name]["contested"])
                else:
                    with self.assertRaisesRegex(ValueError, s.CONTEST):
                        with queue.take(self.path.name) as worker:
                            worker.call("cycles", [], {})
                    self.assertFalse(queue.report["tickets"])

    def test_device_guard_and_disk_faults_always_stop(self):
        s.completed(self.meta, True)
        for change in (dict(device=True), dict(device_streak=1), dict(events=["kIOGPU"]), dict(watchdog="cycles"),
                       dict(held=570), dict(limit_s=571), dict(observed_command_ms=100), dict(interrupted=True),
                       dict(competitors=[[1, "blender"]]), dict(diagnostic_error="failed audit")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                s.completed(dict(self.meta, **change), True)
        cmd, = self.meta["commands"]
        for changes in (dict(rc=1), dict(flags=dict(s.FLAGS, NB_REVIEW_GUARD_MS="0")),
                        dict(flags=dict(s.FLAGS, NB_CORE_PACED="0")), dict(flags={})):
            with self.assertRaises(ValueError):
                s.completed(dict(self.meta, commands=[dict(cmd, **changes)]), True)
        with patch.object(s.p.shutil, "disk_usage", return_value=SimpleNamespace(free=s.p.FLOOR-1)):
            with self.assertRaisesRegex(ValueError, "4 GB"):
                s.p.DiskGuard(self.root).attach("post", 1)

    def test_device_failure_beats_ffmpeg_in_stop_report(self):
        self.assertEqual(s.stopped(self.root, Exception())["kind"], "ffmpeg_contention")
        (self.path / "cycles.log").write_text("NB_REVIEW_LIMIT ms=100.001 status=4")
        self.assertEqual(s.stopped(self.root, Exception())["kind"], "gpu_failure")
        self.meta.update(watchdog="cycles", device=True)
        self.store()
        self.assertEqual(s.stopped(self.root, Exception())["kind"], "watchdog")

    def test_candidate_only_temporary_worker_and_protocol(self):
        side = self.root / "candidate"
        side.mkdir()
        binary = side / "instanced"
        binary.write_text("NB_REVIEW_DEVICE NB_REVIEW_COMMANDS NB_REVIEW_LIMIT")
        binary.chmod(0o700)
        original = (s.p.HUGE / "project.py").read_text()
        for phase in ("capture", "timing"):
            spec = dict(phase=phase)
            dest = self.root / phase
            dest.mkdir()
            huge = s.prepare_worker(side if phase == "capture" else self.root, dest, spec)
            path = huge.parents[1] / "target/release/examples/instanced"
            self.assertEqual(path.resolve(), binary)
            self.assertEqual((huge / "project.py").read_text(),
                             original.replace('job.get("timing_samples", 32), 3', 'job.get("timing_samples", 32), 1')
                             if phase == "capture" else original)
            self.assertEqual((s.p.HUGE / "project.py").read_text(), original)
            self.assertNotIn("main", spec["revisions"])
        binary.write_text("unguarded")
        with self.assertRaisesRegex(ValueError, "command limit"):
            s.prepare_worker(side, self.root, dict(phase="capture"))

    def test_capture_cannot_authorize_timing_after_failure_or_missing_reference(self):
        for status, above in (("stopped", True), ("captured", False), ("incomplete", True)):
            s.write(self.root / "summary.json", dict(phase="capture", status=status, rounds=[{}],
                                                    reference=dict(convergence=dict(above_floor=above))))
            with self.assertRaisesRegex(ValueError, "verified capture"):
                s.eligible(self.root, {})
        s.write(self.root / "summary.json", dict(phase="capture", status="captured", rounds=[{}], binary="old",
                                                reference=dict(convergence=dict(above_floor=True))))
        with self.assertRaisesRegex(ValueError, "different capture"):
            s.eligible(self.root, dict(binary="new"))

    def test_no_false_metal_completion(self):
        receipt = ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple M5 Max registry=123\n"
                   "NB_REVIEW_COMMANDS count=17 peak_ms=1.2 submitted=17\n")
        devices = ["Apple M5 Max (GPU - 40 cores)"]
        self.assertEqual(s.p.guard(receipt, 1, devices)["count"], 17)
        for change in (receipt.replace("submitted=17", "submitted=18"), receipt.replace("1.2", "100"),
                       receipt.replace("rt=1", "rt=0"), receipt+"NB_REVIEW_LIMIT", receipt.replace("M5", "M4")):
            with self.assertRaises(ValueError):
                s.p.guard(change, 1, devices)

    def test_one_frame_adaptive_histogram(self):
        cap = 96
        frame = dict(histogram=[0]*97, exposure=1., target=.01, minimum=64, step=16,
                     cap=cap, pilot=80, mean=88., min=80, max=96)
        frame["histogram"][80] = frame["histogram"][96] = 1
        trace = dict(denoiser="metal_oidn", denoise_guides=True, noisy_guides=False,
                     guide_prefilter="accurate", guide_normal="camera_forward_z", reconstructed_guides=True,
                     shared_filter=False, shared_film=True, sample_group=1, adaptive=dict(estimator="cycles_half",
                     filter="inverse_cdf", detail="oidn", tile=1, target=.01, pilot=80, frames=[frame]))
        controls = dict(res=[2, 1], use_adaptive_sampling=True, adaptive_threshold=.01)
        with patch.object(s, "check_trace"):
            info = s.sampling(trace, controls, cap, 17431, 1)
            self.assertEqual(info["means"], [88])
            for change in (dict(guide_normal="world"), dict(noisy_guides=True), dict(guide_prefilter="none")):
                with self.assertRaises(ValueError):
                    s.sampling(dict(trace, **change), controls, cap, 17431, 1)
            frame["histogram"][80] = 0
            with self.assertRaises(ValueError):
                s.sampling(trace, controls, cap, 17431, 1)


if __name__ == "__main__":
    unittest.main()
