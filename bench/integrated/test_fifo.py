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
        self.log = stack.enter_context(contextlib.redirect_stderr(io.StringIO()))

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

    def test_competitor_rejects_before_launch(self):
        self.busy.return_value = [("1234", "Blender")]
        with patch.object(locked.subprocess, "Popen") as start:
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
