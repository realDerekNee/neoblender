"""Pure project runner checks. No Blender, assembly, queue or rendering."""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import projects
from inventory import CLAMP, DEPTH
from release_policy import camera_parameters


class ProjectTests(unittest.TestCase):
    device = "Apple M5 Max (GPU - 40 cores)"
    log = ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple M5 Max registry=123456789\n"
           "NB_REVIEW_COMMANDS count=79 peak_ms=4.984 submitted=79\n")

    def test_guard(self):
        receipt = projects.guard(self.log * 2, 2, [self.device])
        self.assertEqual(receipt["count"], 158)
        self.assertEqual(receipt["registry"], "123456789")
        self.assertEqual(receipt["peak_ms"], 4.984)

    def test_invalid_commands(self):
        for text in [
            self.log.replace("submitted=79", "submitted=80"),
            self.log.replace("rt=1", "rt=0"),
            self.log.replace("4.984", "100.00"),
            self.log.replace("M5 Max", "M4 Pro"),
            self.log + "NB_REVIEW_LIMIT",
            self.log + "NB_OIDN_LIMIT 123",
            self.log * 2,
            self.log.replace(" registry=123456789", ""),
        ]:
            with self.subTest(log=text), self.assertRaises(ValueError):
                projects.guard(text, 1, [self.device])
        with self.assertRaises(ValueError):
            projects.guard(self.log + self.log.replace("123456789", "1111"), 2, [self.device])

    def test_monitor_release(self):
        queue = projects.CheckedQueue.__new__(projects.CheckedQueue)
        queue.out = projects.ROOT
        ticket = SimpleNamespace(memory=None)

        @contextmanager
        def take(_):
            yield ticket

        queue.queue = SimpleNamespace(take=take)
        proc = Mock()
        with patch.object(projects.shutil, "disk_usage", return_value=SimpleNamespace(free=projects.FLOOR-1)):
            with self.assertRaisesRegex(ValueError, "4 GB"):
                with queue.take("fixture") as claimed:
                    claimed.memory.wait(proc, .75)
        proc.wait.assert_not_called()
        self.assertIsNone(ticket.memory)

    def test_active_sampling(self):
        self.assertEqual(len(projects.SCENES), 8)
        for name in projects.SCENES:
            self.assertEqual(projects.TARGETS[name]["seeds"], [17431])
        policy = dict(samples=projects.CAP, use_adaptive_sampling=True, adaptive_threshold=.01)
        _, _, first, _ = camera_parameters(policy, projects.CAP)
        self.assertLess(first, projects.CAP)
        self.assertEqual(first, 80)

    def test_archived_junk_only(self):
        self.assertIsNone(projects.expanded(projects.ROOT, projects.SCENES["junk-shop"]))


class ContestedTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.src = self.root / "spring"
        self.out = self.root / "spring-diagnostic"
        name = "spring-000-1-cycles"
        self.ticket = self.src / "tickets" / name
        self.ticket.mkdir(parents=True)
        self.film = self.src / "round-1/cycles"
        self.film.mkdir(parents=True)
        target = dict(projects.TARGETS["spring"], res=[2, 1])
        self.enterContext(patch.dict(projects.TARGETS, spring=target))
        projects.Image.new("RGB", (2, 1)).save(self.film / "frame.png")
        (self.film / "frame.rgb").write_bytes(bytes(24))
        settings = dict(use_denoising=True, use_adaptive_sampling=True, use_sample_subset=False,
                        adaptive_threshold=.01, adaptive_min_samples=0, film_exposure=1.)
        sampling = dict(settings, protocol=projects.cycles_policy.POLICY, reference=False,
                        layers=[["L", True]], **projects.cycles_policy.DENOISING)
        transport = dict(target, **settings, backend="GPU", rt="ON", devices=["GPU"], layers=[["L", True, 0]],
                         **dict(zip(DEPTH+CLAMP, target["bounces"]+target["clamp_and_glossy"])))
        camera = dict(camera="Camera", frame=5)
        result = dict(blender="5.3.0", version="02f0899d78e3", persistent=True, transport=transport,
                      sampling=sampling, configured=[], project_device=[], project=dict(missing=[]),
                      rows=[dict(seed=17431, spp=96, ms=[9., 6., 4.], rgb_sha256=projects.digest(self.film/"frame.rgb"))])
        log = self.ticket / "cycles.log"
        log.write_text("UNIFIED_BLENDER_02f0899d78e3\nREVIEW_CAMERA " + json.dumps(camera)
                       + "\nTRANSPORT " + json.dumps(transport)
                       + "\nFRAME 96 17431 9.0\nFRAME 96 17431 6.0\nFRAME 96 17431 4.0\nRESULT " + json.dumps(result))
        args = dict(src="spring.blend", blend="spring.blend", backend="cycles", reference=False,
                    dest=str(self.src / ".scratch/1-cycles"), sweep="96:17431:3", timing_samples=96,
                    cycles_protocol=projects.cycles_policy.POLICY)
        command = dict(rc=0, log="cycles.log", start=2, end=3, flags=dict(projects.PACED, NB_REVIEW_GUARD_MS="100"),
                       argv=[str(projects.BLENDER), str(projects.HUGE / "project.py"), "--", json.dumps(args)])
        error = "external render, encode or compilation in lease"
        self.lease = dict(ticket=name, valid=False, device=False, events=[], device_streak=0, limit_s=570,
                          take=1, end=4, held=3, competitors=[[123, "ffmpeg"]], commands=[command],
                          files={"cycles.log": projects.digest(log)}, error=error)
        projects.write(self.ticket / "lease.json", self.lease)
        row = dict(order=["cycles", "candidate"], seed=17431, quality=None,
                   arms=dict(cycles=dict(ticket=name, role="cycles", status="incomplete")))
        old = dict(scene="spring", cap=96, target=target, status="stopped", error="ValueError: "+error,
                   start=0, end=5, main=dict(status="blocked"), source="spring.blend", rounds=[row],
                   inputs={}, reference={}, revisions={}, binary={}, bulk_mesh=False, unpack="numpy",
                   blender_sha256="fake", oidn_sha256="fake")
        projects.write(self.src / "summary.json", old)

    def test_rejects_device_events_other_competitors_and_existing_attempts(self):
        for change in (dict(events=["GPU error"]), dict(device=True), dict(held=570), dict(watchdog="cycles"),
                       dict(competitors=[]), dict(competitors=[[1, "blender"]]), dict(valid=True),
                       dict(commands=[dict(self.lease["commands"][0], rc=1)]), dict(files={})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                projects.write(self.ticket / "lease.json", dict(self.lease, **change))
                projects.contested_cycles(self.src, "spring")
        projects.write(self.ticket / "lease.json", self.lease)
        (self.src / "tickets/spring-000-export0").mkdir()
        with self.assertRaisesRegex(ValueError, "another attempt"):
            projects.contested_cycles(self.src, "spring")

    def test_damaged_linear_film(self):
        (self.film / "frame.rgb").write_bytes(bytes(23))
        with self.assertRaisesRegex(ValueError, "changed pixels"):
            projects.contested_cycles(self.src, "spring")

    def test_only_candidate_once_and_no_contested_clocks(self):
        argv = ["projects.py", "--scene", "spring", "--artifacts", str(self.root),
                "--diagnostic-after-contested-cycles", str(self.src)]
        sha = projects.digest(self.src / "summary.json")
        digest = projects.digest
        with patch("sys.argv", argv), patch.object(projects, "CheckedQueue"), patch.object(projects, "check_space"), \
                patch.object(projects, "digest", side_effect=lambda p: digest(p) if self.root in p.parents else "fake"), \
                patch.object(projects, "project", return_value=(self.root / "spring.blend", {})), \
                patch.object(projects, "worker", side_effect=lambda a, s, r: r.update(
                    binary={}, revisions={}, bulk_mesh=False, unpack="numpy")), \
                patch.object(projects, "setup_reference", return_value={}), \
                patch.object(projects.Project, "capture", lambda ctx: setattr(ctx, "layers", {})), \
                patch.object(projects.Project, "arm", autospec=True) as arm:
            projects.main()
            with self.assertRaisesRegex(ValueError, "already attempted"):
                projects.main()
        arm.assert_called_once()
        self.assertEqual(arm.call_args.args[2:5], ("candidate", 17431, 1))
        self.assertEqual(projects.digest(self.src / "summary.json"), sha)
        result = projects.data(self.out / "summary.json")
        self.assertTrue(result["visual_only"])
        self.assertNotIn("median_ms", result)
        self.assertIsNone(result["rounds"][0]["quality"])
        receipt = result["rounds"][0]["arms"]["cycles"]
        self.assertFalse(receipt["timing_valid"])
        self.assertFalse({"first_ms", "raw_ms", "warm_ms", "process_ms", "linear"}.intersection(receipt))
        self.assertEqual(receipt["png_sha256"], projects.digest(self.out / "round-1/cycles/frame.png"))


if __name__ == "__main__":
    unittest.main()
