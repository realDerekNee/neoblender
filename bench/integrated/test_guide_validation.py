import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from guide_validation import flags, inspect, SCENE, SIZES


class GuideValidation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def fixture(self, level, lanes, bounded):
        w, h = SIZES[level]
        cmd = ["gpu_bench", "still", str(SCENE), str(w), str(h), "4", "2", str(self.root)]
        receipt = {"flags": flags(level, lanes, bounded), "args": cmd}
        (self.root / "request.json").write_text(json.dumps(receipt))
        log = "Metal API Validation Enabled\n"
        if level == "shader":
            log += "Metal Shader Validation Enabled\n"
        count = 1 if level == "shader" else (9 if bounded else 3)
        for _ in range(2):
            if bounded:
                log += f"nb: bounded guides samples=8 lanes={lanes} inflight=1\n"
            log += f"nb: guide commands={count} pixel_cap={8192 if bounded else 32768} max_ms=1\n"
        log += json.dumps(dict(mode="still", device="metal", w=w, h=h, spp=4, denoiser="oidn-quality-metal"))
        (self.root / "log").write_text(log)
        np.ones((h, w, 3), dtype="<f4").tofile(self.root / "frame.f32")
        return log

    def test_all_boundaries(self):
        for level in SIZES:
            for lanes in (0, 4):
                for bounded in (True, False):
                    self.fixture(level, lanes, bounded)
                    inspect(self.root, level, lanes, bounded)

    def test_no_silent_fallback(self):
        log = self.fixture("shader", 4, True)
        for bad in ("Metal API Validation Enabled", "Metal Shader Validation Enabled", "inflight=1",
                    "guide commands=1", "oidn-quality-metal", "lanes=4", "pixel_cap=8192"):
            (self.root / "log").write_text(log.replace(bad, "missing", 1))
            with self.assertRaises(ValueError, msg=bad):
                inspect(self.root, "shader", 4, True)
        for fault in ("GPU hang", "MTLCommandBufferError", "Metal retry", "out of bounds"):
            (self.root / "log").write_text(fault + "\n" + log)
            with self.assertRaises(ValueError, msg=fault):
                inspect(self.root, "shader", 4, True)

    def test_wrong_flags_rejected(self):
        self.fixture("api", 0, False)
        with self.assertRaises(ValueError):
            inspect(self.root, "api", 4, False)

    def test_metal_gpu_banner_still_requires_api_banner(self):
        log = self.fixture("shader", 4, True).replace("Metal Shader", "Metal GPU")
        (self.root / "log").write_text(log)
        inspect(self.root, "shader", 4, True)
        (self.root / "log").write_text(log.replace("Metal API Validation Enabled", ""))
        with self.assertRaises(ValueError):
            inspect(self.root, "shader", 4, True)


if __name__ == "__main__":
    unittest.main()
