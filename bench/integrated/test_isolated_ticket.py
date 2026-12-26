import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import isolated_ticket as ticket


class IndependentTurns(unittest.TestCase):
    def test_only_own_group_is_ignored(self):
        snapshot = """ 9 8 /Some Space/Blender.app/Contents/MacOS/Blender
          8 8 /usr/bin/python
          7 4 /path/rustc
          6 4 /path/cargo
          5 5 Blender
          3 5 /bin/instanced
          2 1 /usr/bin/cargo-fmt"""
        self.assertEqual(ticket.competing(snapshot, 8), [
            (7, "rustc"), (6, "cargo"), (5, "blender"), (3, "instanced"),
        ])
        self.assertIn((9, "blender"), ticket.competing(snapshot))

    def test_postflight_discards_entire_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "series"
            queue = type("Queue", (), {
                "LOCK": directory, "_holder": staticmethod(os.getpid),
                "gpu_lock": staticmethod(lambda name: contextlib.nullcontext())})
            calls = iter([[(9, "cargo")], [], [], [], [(2, "blender")], [], [], []])
            with patch.object(ticket, "check", side_effect=lambda group=None: (
                    [] if group else next(calls))), patch.object(ticket.time, "sleep"):
                rc = ticket.run(queue, "bench", out, [sys.executable, "-c", "print('A B')"])
            self.assertEqual(rc, 0)
            self.assertFalse((out / "try-1/trial.log").exists())
            self.assertEqual((out / "try-2/trial.log").read_text(), "A B\n")
            self.assertFalse(json.loads((out / "try-2/ticket.json").read_text())["accepted"])
            self.assertEqual((out / "accepted").resolve(), out.resolve() / "try-3")

    def test_timeout_limit(self):
        with self.assertRaises(ValueError):
            ticket.run(None, "invalid", None, ["render"], 601)
