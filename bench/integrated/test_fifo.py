"""Offline tests of the integration client. Never register a real GPU ticket."""

import contextlib
import io
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import locked


class QueueClient(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        scratch = locked.ROOT / ".integrate"
        scratch.mkdir(exist_ok=True)
        self.tmp = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=scratch)))
        self.pidfile = self.tmp / "owner"
        self.pidfile.write_text(str(os.getppid()))
        self.script = self.tmp / "gpu_lock.py"
        self.script.touch()
        stack.enter_context(patch.object(locked, "SCRIPT", self.script))
        stack.enter_context(patch.object(locked, "LOCK", self.pidfile))
        self.busy = stack.enter_context(patch.object(locked.quiet, "competing", return_value=[]))
        stack.enter_context(patch.dict(os.environ, {"INTEGRATED_LOCK_OWNER": ""}))
        # The synthetic monotonic clock is independent of an enclosing round.
        os.environ.pop("INTEGRATED_STOP_AT", None)
        self.log = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def test_limits_are_not_clean_trials(self):
        for group in ("0 0 1", "1 0 0", "0 12 0"):
            line = "nb: ray limits traversal={} shadow={} bounce={}".format(*group.split())
            self.assertEqual(locked.quiet.discard_reason(line), "ray limit reached")
        self.assertIsNone(locked.quiet.discard_reason("nb: ray limits traversal=0 shadow=0 bounce=0"))

    def test_block_known_perfume_hang_before_launch(self):
        import stills
        with self.assertRaisesRegex(ValueError, "perfume"), patch.object(stills, "run") as run:
            stills.neo(self.tmp, "perfume_glass", 233, cap=192)
        run.assert_not_called()

    def test_register_before_competitor_check(self):
        with patch.object(locked.subprocess, "run") as run:
            locked.locked(["dummy", "two words"], env={})
        self.busy.assert_not_called()
        self.assertEqual(run.call_args.args[0], [
            sys.executable, self.script, "run", "--", sys.executable, locked.HERE,
            "--inside", "dummy", "two words",
        ])

    def test_no_polling_fallback_or_private_queue(self):
        with patch.object(locked.subprocess, "run") as run:
            for key in ("GPU_LOCK_FILE", "GPU_QUEUE_DIR", "GPU_LOCK_OLD_SCRIPTS"):
                with self.assertRaises(ValueError):
                    locked.locked(["dummy"], env={key: "private"})
            self.script.unlink()
            with self.assertRaises(FileNotFoundError):
                locked.locked(["dummy"], env={})
            run.assert_not_called()

    def test_parent_batch_does_not_queue_again(self):
        with patch.dict(os.environ, INTEGRATED_LOCK_OWNER="987"), patch.object(locked.subprocess, "run") as run:
            locked.locked(["dummy"])
        self.assertEqual(run.call_args.args[0], [sys.executable, locked.HERE, "--batch-child", "987", "dummy"])

    def test_mismatch_or_expired_slot_prevents_launch(self):
        with patch.object(locked.subprocess, "Popen") as start:
            self.pidfile.write_text("0")
            with self.assertRaises(RuntimeError):
                locked.inside(["dummy"])
            self.pidfile.write_text(str(os.getppid()))
            t = time.time() - locked.quiet.MAX_JOB_SECONDS - 5
            os.utime(self.pidfile, (t, t))
            self.assertEqual(locked.inside(["dummy"]), 76)
            start.assert_not_called()

    def test_idle_worker_requires_continuity(self):
        from studio_idle import Monitor, still_idle
        old = (1, 2, 3, 4, 5, 100, 10, 4)
        new = (1, 2, 3, 4, 5, 5100, 700000010, 4)
        self.assertTrue(still_idle(old, new))
        self.assertTrue(still_idle(old, (1, 9, 6, 27, 5, 10000, 700000010, 4)))
        for index in [0,1,2,3,4,5,7]:
            changed = list(new)
            changed[index] += 1_000_000
            self.assertFalse(still_idle(old, tuple(changed)))
        m = Monitor()
        busy = [("1234", "Blender")]
        with patch("studio_idle.sample", return_value=new):
            self.assertEqual(m.screen(busy, running=True), busy)
        m.previous["1234"] = old
        self.assertTrue(m.screen([], running=True))

    def test_competitor_rejects_before_launch(self):
        self.busy.return_value = [("1234", "Blender")]
        with patch("studio_idle.sample", return_value=None), patch.object(locked.subprocess, "Popen") as start:
            self.assertEqual(locked.inside(["dummy"]), 75)
            start.assert_not_called()

    def test_fallback_retry_and_lock_replacement_fail_closed(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for message in ("GPU path tracer unavailable", "nb: Metal retry 1", "MTLCommandBufferErrorDomain"):
                self.assertEqual(locked.inside([sys.executable, "-c", f"print({message!r})"]), 76)
            replace = ("from pathlib import Path; import sys; p=Path(sys.argv[1]); "
                       "q=p.with_suffix('.new'); q.write_bytes(p.read_bytes()); q.replace(p)")
            self.assertEqual(locked.inside([sys.executable, "-c", replace, self.pidfile]), 76)

    def test_overdue_running_child_stops_with_whole_group(self):
        with patch.object(locked.subprocess, "Popen") as spawn, patch.object(locked.quiet, "stop_child") as stop:
            child = spawn.return_value.__enter__.return_value
            child.communicate.side_effect = locked.subprocess.TimeoutExpired("dummy", 0.65)
            child.poll.return_value = None
            with patch.object(locked.time, "monotonic", side_effect=[0, 0, 610]):
                self.assertEqual(locked.inside(["dummy"]), 76)
            stop.assert_called_once_with(child, group=True)
            self.assertTrue(spawn.call_args.kwargs["start_new_session"])

    def test_reset_guard_inherited_by_child(self):
        check = "import os; assert os.environ['NB_BENCH_STOP_ON_RESET']=='1'"
        self.assertEqual(locked.inside([sys.executable, "-c", check]), 0)

    def test_editing_shell_does_not_enable_guide_reuse_in_a_timed_child(self):
        check = "import os; assert os.environ['NB_STILL_EXACT_GUIDES']=='0'"
        with patch.dict(os.environ, NB_STILL_EXACT_GUIDES="1", HB_STILL_EXACT_GUIDES="1"):
            self.assertEqual(locked.inside([sys.executable, "-c", check]), 0)
            self.assertEqual(os.environ["NB_STILL_EXACT_GUIDES"], "1")

    def test_no_guide_reuse_on_launch_scoring_or_replay(self):
        import energy
        import measure
        import stills

        self.assertEqual(stills.FLAGS["NB_STILL_EXACT_GUIDES"], 0)
        sample = self.tmp / "stills/sample"
        flags = dict(stills.FLAGS, NB_STILL_EXACT_GUIDES=1)
        with patch.object(stills, "locked") as start, self.assertRaisesRegex(ValueError, "guide reuse"):
            stills.run(sample, [], flags, "", "sample", None, None)
        start.assert_not_called()
        self.assertFalse(sample.exists())
        sample.mkdir(parents=True)
        old = sample / "result.json"
        old.write_text('{"flags":{"HB_STILL_EXACT_GUIDES":"1"},"row":{"scene":"sample"}}')
        with self.assertRaisesRegex(ValueError, "guide reuse"):
            measure.result(old, None)
        with patch.object(energy, "dest", self.tmp, create=True), self.assertRaisesRegex(ValueError, "guide reuse"):
            energy.stills(only="sample")

    def test_competition_after_launch_must_not_auto_repeat(self):
        with patch.object(locked, "competitors", return_value=[("1234", "ffmpeg")]):
            self.assertEqual(locked.inside([sys.executable, "-c", "pass"]), 76)

    def test_known_speaker_hangs_do_not_launch(self):
        import stills
        with patch.object(stills, "run") as run:
            for seed in (233, 2027):
                with self.assertRaises(ValueError):
                    stills.neo(self.tmp, "speaker_light", seed, "fixed128", 128)
            run.assert_not_called()

    def test_failed_trial_logs_survive_reentry(self):
        import stills
        root = self.tmp
        log = root / "trial0.log"
        log.write_text("DISCARD")
        with patch.object(stills, "locked") as start, self.assertRaises(FileExistsError):
            stills.run(root, [sys.executable], {}, "", "test", log, log)
        start.assert_not_called()
        self.assertEqual(log.read_text(), "DISCARD")

    def test_water_readback_skips_other_stills(self):
        import energy
        sample = self.tmp / "stills/speaker_light-paced64-365"
        sample.mkdir(parents=True)
        (sample / "result.json").write_text('{"flags":{"SEED":365},"row":{"scene":"speaker_light"}}')
        with patch.object(energy, "dest", self.tmp, create=True), patch.object(energy, "trial") as run:
            energy.stills(only="water")
            run.assert_not_called()

    def test_single_product_budgets(self):
        import stills
        for scene, caps in (("phone_dark", [160, 256]), ("perfume_glass", [160, 512]),
                            ("speaker_light", [64])):
            with (patch.object(stills, "run") as render,
                  patch.object(stills, "from_file", return_value={}),
                  patch.object(stills, "flag", return_value="0,10,1,12,4,4,12,0,8"),
                  patch.object(stills, "prepare_reference") as create,
                  patch.object(stills, "reference", return_value=self.tmp / "common.png")):
                stills.main("test", [scene])
                create.assert_called_once_with(stills.REPORT / "integrated/test/stills", scene)
                self.assertTrue(all(c.args[-1] == self.tmp / "common.png" for c in render.call_args_list))
                rows = [c.args for c in render.call_args_list]
                self.assertEqual([r[4] for r in rows], [scene] * (1 + len(caps) * 3))
                self.assertEqual([int(r[1][5]) for r in rows[1:]], [n for n in caps for _ in stills.SEEDS])
                self.assertEqual([r[2]["SEED"] for r in rows[1:]], stills.SEEDS * len(caps))
                if scene == "speaker_light":
                    self.assertTrue(all(r[2]["NB_CORE_PACED"] == 1 for r in rows[1:]))

    def test_round_cutoff_only_shortens_the_slot(self):
        with patch.object(locked.subprocess, "Popen") as launch:
            with patch.dict(os.environ, INTEGRATED_STOP_AT="1"):
                self.assertEqual(locked.inside(["dummy"]), 76)
            t = time.time() - locked.quiet.MAX_JOB_SECONDS - 5
            os.utime(self.pidfile, (t, t))
            with patch.dict(os.environ, INTEGRATED_STOP_AT=str(time.time() + 3600)):
                self.assertEqual(locked.inside(["dummy"]), 76)
            launch.assert_not_called()
