"""Exercise the real Mac sweep with a stub process. No GPU or Blender needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mac_vs_cycles as sweep


class ReferenceTest(unittest.TestCase):
    def test_run_needs_clean_metal(self):
        valid = '{"device":"metal"}\n'
        with patch.object(sweep.nv, "sh") as run:
            for output in ("", '{"device":"cpu"}', valid + '{"device":"cpu"}', valid + "nb: Metal retry 1/1"):
                run.return_value = output
                with self.assertRaises(RuntimeError):
                    sweep.metal_run([])
            run.return_value = valid
            self.assertEqual(sweep.metal_run([]), valid)

    def test_cached_reference(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sweep.nv, "sh") as run:
            scene = next(iter(sweep.STILLS))
            path = Path(tmp)
            png = path / "ref.png"
            png.touch()
            expected = {
                "first_ms": 1000,
                "spp": 8192,
                "w": 1280,
                "h": 720,
                "denoise": False,
                "device": "metal",
                "png": str(png),
            }
            run.return_value = json.dumps(expected)
            argv = ["mac_vs_cycles.py", "--out", tmp, "--stages", "nbref", "--scenes", scene, "--ref-spp", "8192"]
            with patch.object(sys, "argv", argv):
                for change in [{"device": "cpu"}, {"png": None}, {"h": 480}, {"denoise": True}, {"spp": 512}]:
                    results = path / "results.json"
                    results.write_text(json.dumps({scene: {"nbref": expected | change}}))
                    run.reset_mock()
                    sweep.main()
                    run.assert_called_once()
                    env = run.call_args.args[1]
                    self.assertEqual(env["BENCH_REQUIRE_GPU"], "1")
                    self.assertEqual(env["BENCH_DEVICE"], "gpu")
                    self.assertEqual(json.loads(results.read_text())[scene]["nbref"], expected)
                    sweep.main()
                    run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
