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

    def test_why_a_row_was_discarded(self):
        with patch.object(sweep.nv, "sh") as run:
            line = "nb: Metal retry 1/1, restarting at sample 5200 (Metal trace command 24 failed)"
            run.return_value = '{"device":"metal"}\n' + line + "\n" + "x" * 1000
            with self.assertRaisesRegex(RuntimeError, "sample 5200"):
                sweep.metal_run([])
            run.return_value = '{"device":"cpu","spp":8192}'
            with self.assertRaisesRegex(RuntimeError, "cpu at 8192"):
                sweep.metal_run([])
            run.return_value = '{"device":'
            with self.assertRaisesRegex(RuntimeError, "malformed"):
                sweep.metal_run([])
            run.side_effect = RuntimeError(
                "gpu_bench still ...\nGPU benchmark failed before CPU fallback (timeout)"
            )
            with self.assertRaisesRegex(RuntimeError, "^GPU benchmark failed"):
                sweep.metal_run([])

    def test_partial_sweeps_are_never_accepted(self):
        cmd = ["gpu_bench", "still", "scene.nb", 100, 60, "16,128"]
        rows = [json.dumps({"device": "metal", "w": 100, "h": 60, "spp": s}) for s in (16, 128)]
        with patch.object(sweep.nv, "sh") as run:
            for invalid in [rows[:1], rows[::-1], rows + rows]:
                run.return_value = "\n".join(invalid)
                with self.assertRaisesRegex(RuntimeError, "wrong Metal sweep"):
                    sweep.metal_run(cmd)
            run.return_value = "\n".join(rows)
            self.assertEqual(sweep.metal_run(cmd), run.return_value)

    def test_report_alone_rejects_stale_cpu_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = Path(tmp) / "test.png"
            png.touch()
            ref = {"w": 64, "h": 36, "spp": 8192, "png": str(png)}
            raw = dict(ref, device="metal", denoise=False)
            point = dict(raw, spp=16, denoise=True)
            record = {"ref": ref, "nbref": raw, "nb_auto": [point]}
            sweep.validate_cached_metal("test", record)
            for change in ({"device": "cpu"}, {"spp": 512}, {"denoise": None}):
                with self.assertRaisesRegex(RuntimeError, "rerun nbref"):
                    sweep.validate_cached_metal("test", dict(record, nbref=raw | change))
            for change in ({"device": "cpu"}, {"h": 72}, {"png": ""}):
                with self.assertRaisesRegex(RuntimeError, "nb_auto at 16"):
                    sweep.validate_cached_metal("test", dict(record, nb_auto=[point | change]))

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
            argv = [
                "mac_vs_cycles.py",
                "--out",
                tmp,
                "--stages",
                "nbref",
                "--scenes",
                scene,
                "--ref-spp",
                "8192",
            ]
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
