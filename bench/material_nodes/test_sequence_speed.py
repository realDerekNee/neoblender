"""Reject interpreter fallback and keep cold starts out of warm frame medians."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import sequence_speed as speed


class SequenceSpeed(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.modes = []

    def draw(self, directory, frames, spp, seed, probe):
        self.assertEqual((spp, seed, probe), (64, 117, False))
        mode = os.environ["NB_COMPILE_NODES"]
        self.modes.append(mode)
        for i in frames:
            if mode != "0" and self.compile:
                print("material nodes: specialized")
            d = directory / f"{i:06d}"
            d.mkdir(parents=True, exist_ok=True)
            ms = 999 if i == frames[0] else 10 if mode == "0" else 11
            result = dict(compilation=mode, ms=[ms], trace_ms=[ms - 1], binary_sha256="same")
            (d / "render.json").write_text(json.dumps(result))

    def measure(self, compile_frames):
        self.compile = compile_frames
        with patch.object(speed.animation, "lease", return_value=[]), patch.object(
            speed.animation, "render_frames", self.draw
        ), patch.object(speed, "prepare", return_value=([7, 8, 9], 64)):
            return speed.measure(self.root / "source", self.root / "out", "quality", 1)

    def test_interleaved_measurement(self):
        res = self.measure(True)
        self.assertEqual(self.modes, ["0", "quality", "quality", "0"])
        self.assertEqual(res["ms"], dict(fixed=10, graph=11, ratio=1.1))
        self.assertEqual(res["trace_ms"]["graph"], 10)
        self.assertEqual(len(json.loads((self.root / "out/samples.json").read_text())), 12)

    def test_no_fallback(self):
        with self.assertRaisesRegex(RuntimeError, "specialized frame count"):
            self.measure(False)
