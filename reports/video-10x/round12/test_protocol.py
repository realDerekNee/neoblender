"""CPU-only negative controls. No scene geometry, no pilot or scored pixels."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import run12 as trial


class TrialChecks(unittest.TestCase):
    def test_fifo_ticket_per_measurement_and_release_on_failure(self):
        import sys
        import os
        import types

        events = []

        @contextlib.contextmanager
        def queue(label):
            events.append(("start", label))
            try:
                yield
            finally:
                events.append(("end", label))

        with (
            tempfile.TemporaryDirectory(dir=trial.r) as work,
            patch.object(trial.b, "lock_path", Path(work) / "dummy"),
            patch.dict(sys.modules, {"gpu_lock": types.SimpleNamespace(gpu_lock=queue)}),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            path = trial.b.lock_path
            path.write_text(str(os.getpid()))
            with self.assertRaises(ValueError):
                with trial.b.exclusive("first"):
                    raise ValueError()
            with trial.b.exclusive("second") as (fd, entry):
                self.assertEqual(path.stat().st_ino, entry["inode"])
                self.assertTrue(entry["exclusive"])
            # Our code may only read the file. The external helper is its owner.
            self.assertEqual(path.read_text(), str(os.getpid()))
            self.assertEqual(
                events, [("start", "first"), ("end", "first"), ("start", "second"), ("end", "second")]
            )

    def test_unannounced_single_dispatch_is_detected(self):
        self.assertFalse(trial.configuration(dict(finished=2, config=[[4, 5], [1, 5]]), 4))
        self.assertFalse(trial.configuration(dict(finished=1, config=[[4, 0]]), 4))
        self.assertTrue(trial.configuration(dict(finished=1, config=[[4, 11]]), 4))

    def test_failed_prefix_is_not_carried_into_a_fresh_denoiser(self):
        attempts = []

        def fake_run(fd, cmd, log, **env):
            _, _, w, h, _, _, start, count, dst = cmd
            attempts.append((int(start), int(count)))
            count = 2 if len(attempts) == 1 else int(count)
            dst.write_bytes(bytes(int(w) * int(h) * count * 4))
            lines = [f"frame {i} at 0.32s" for i in range(int(start), int(start) + count)]
            return dict(code=int(len(attempts) == 1), result=dict(frames=count, spp=64)), lines

        with tempfile.TemporaryDirectory(dir=trial.r) as work, patch.object(trial.b, "run", fake_run):
            data, jobs = trial.raw(None, None, Path(work), "take", 8, 6, 180, 20, 1)
            self.assertEqual(attempts, [(180, 20), (180, 20)])
            self.assertEqual([x["finished"] for x in jobs], [0, 20])
            self.assertEqual({f.name for f, _ in data}, {"take-180-1.rgba"})

    def test_changed_last_column_only_at_tail(self):
        def fake_frame(fd, d, root, label, w, h, i, n, packet):
            a = np.full((h, w, 4), 100, "u1")
            if i == 234 and packet > 1:
                a[:, -1, :3] = 0
            f = root / f"{label}-{i}.rgba"
            a.tofile(f)
            return [(f, 0)], [dict(finished=n, config=[[4, 7]] if packet > 1 else [])]

        with (
            tempfile.TemporaryDirectory(dir=trial.r) as work,
            patch.object(trial, "raw", fake_frame),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rows = trial.preflight(None, None, Path(work))
        self.assertEqual([row["frame"] for row in rows if row["veto"]], [234])
        self.assertGreater(rows[-1]["stats"]["border"], 99)
        self.assertEqual(rows[-1]["stats"]["centre"], 0)

    def test_cooldown_precedes_even_the_first_shared_lock_attempt_after_failure(self):
        import common12
        import types

        t = [100.0]
        calls = []

        def advance(seconds):
            t[0] += seconds

        fake_time = types.SimpleNamespace(time=lambda: t[0], sleep=advance, strftime=lambda _: str(t[0]))

        @contextlib.contextmanager
        def enter(tag):
            calls.append((tag, t[0]))
            yield 99, {}

        with (
            tempfile.TemporaryDirectory(dir=trial.r) as folder,
            patch.object(common12, "r", Path(folder)),
            patch.object(common12, "p", Path(folder)),
            patch.object(common12, "time", fake_time),
            patch.object(common12.gpu_guard, "master", enter),
        ):
            with self.assertRaises(ValueError):
                with common12.master("fault"):
                    advance(10)
                    raise ValueError()
            with common12.master("first"):
                advance(10)
            with common12.master("next"):
                pass
            self.assertEqual(calls, [("fault", 100.0), ("first", 141.0), ("next", 182.0)])


if __name__ == "__main__":
    unittest.main()
