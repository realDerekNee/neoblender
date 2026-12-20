"""Exercise repeat comparisons without a GPU or project download."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from check_repeats import check
from PIL import Image
from PIL.PngImagePlugin import PngInfo


class RepeatedFrame(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "trace" / "junk"
        self.post = self.root / "ctrace" / "junk"
        self.trace.mkdir(parents=True)
        self.post.mkdir(parents=True)
        raw = bytes(12)
        row = {"sha": hashlib.sha256(raw).hexdigest()}
        render = {
            "args": {"tag": "trace", "repeat": 2},
            "key": "junk",
            "sha256": "project",
            "spp": 32,
            "seed": 42,
            "width": 1,
            "height": 1,
            "trace_ms": [10.0, 9.0],
        }
        post = {
            "args": {"source": "trace"},
            "key": "junk",
            "sha256": "project",
            "rows": [row, row],
        }
        (self.trace / "result.json").write_text(json.dumps(render))
        (self.post / "result.json").write_text(json.dumps(post))
        for i in range(2):
            (self.trace / f"{i}.film").write_bytes(bytes(48))
            (self.post / f"{i}.rgb").write_bytes(raw)
            info = PngInfo()
            info.add_text("time", str(i))
            Image.new("RGB", (1, 1)).save(self.post / f"{i}.png", pnginfo=info)

    def test_different_metadata_ok_but_single_ao_bit_matters(self):
        self.assertTrue(check(self.root, "trace", "junk")["identical"])
        (self.trace / "1.film").write_bytes(bytes(32) + b"\x01" + bytes(15))
        self.assertFalse(check(self.root, "trace", "junk")["identical"])

    def test_different_pixel_and_corrupted_linear_output(self):
        Image.new("RGB", (1, 1), (0, 0, 1)).save(self.post / "1.png")
        self.assertFalse(check(self.root, "trace", "junk")["identical"])
        (self.post / "1.rgb").write_bytes(bytes(11) + b"\x01")
        with self.assertRaisesRegex(ValueError, "compositor log"):
            check(self.root, "trace", "junk")

    def test_missing_pass_is_rejected(self):
        (self.trace / "0.film").write_bytes(bytes(16))
        with self.assertRaisesRegex(ValueError, "buffer size"):
            check(self.root, "trace", "junk")
