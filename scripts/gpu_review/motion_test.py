"""Synthetic receipts and arrays only. No device, worker or queue access."""
import json
import unittest
from unittest.mock import Mock
from pathlib import Path
import tempfile

import numpy as np

import motion


def fixture(cpu=False):
    n = motion.N
    d = dict(width=motion.W, height=motion.H, frames=n, frame_range=[0, n-1],
             requested_spp=64 if cpu else motion.SPP, gpu=not cpu, gpu_pipeline_slots=int(not cpu),
             cpu_frames=n if cpu else 0, single_frame_gpu_frames=0, static_reuse_frames=0,
             sample_reuse_frames=0, denoiser="guided" if cpu else "metal-nn",
             timing=dict(trace_gpu_ms=3, denoise_post_gpu_ms=1))
    cli = dict(schema="neoblender-cli-v1", ok=True, artifacts=[dict(kind="mp4", details=d)])
    counts = "" if cpu else f"verified_shutter {motion.W*motion.H} {motion.SPP}\n" * n
    guard = ("count=0 peak_ms=0.000 submitted=0" if cpu else "count=45 peak_ms=4.251 submitted=45")
    return ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple GPU registry=123\n"
            + counts + json.dumps(cli) + "\nNB_REVIEW_COMMANDS " + guard + "\n")


class MotionTest(unittest.TestCase):
    def test_stop_while_running(self):
        with tempfile.TemporaryDirectory() as folder:
            monitor = motion.DiskFloor(Mock(), Path(folder))
            monitor.attach("native", 1)
            worker = Mock()
            msg = "nb: Metal shutter failed (incomplete), switching to individual frames"
            (Path(folder) / "native.log").write_text(msg)
            with self.assertRaises(ValueError):
                monitor.wait(worker, .25)
            worker.wait.assert_not_called()
            with self.assertRaises(ValueError):
                motion.verify(fixture() + msg, False)

    def test_worker_proof(self):
        self.assertEqual(motion.verify(fixture(), False)["verified_shutter_frames"], motion.N)
        self.assertEqual(motion.verify(fixture(True), True)["commands"], 0)
        for old, new in (("submitted=45", "submitted=44"), ("peak_ms=4.251", "peak_ms=100.000"),
                         ("verified_shutter", "omitted"), ("metal-nn", "none"), ("rt=1", "rt=0"),
                         ('"cpu_frames": 0', '"cpu_frames": 1'), ("4.251", "0.000"),
                         ('"denoise_post_gpu_ms": 1', '"denoise_post_gpu_ms": 0')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                motion.verify(fixture().replace(old, new, 1), False)
        with self.assertRaises(ValueError):
            motion.verify(fixture() + "nb: retrying Metal shutter\n", False)

    def test_signed_difference(self):
        raw = np.array([255, 0, 15], dtype=np.uint8).reshape((3, 1, 1, 1))
        result, image = motion.metrics(raw, 255-raw)
        self.assertEqual(result["temporal_rmse"], [510, 30])
        self.assertEqual(result["worst_transition_end"], 1)
        self.assertEqual(image.ravel().tolist(), [255, 120])
        # A constant colour shift is a spatial error, not an extra flicker.
        reference = raw // 2
        result, _ = motion.metrics(reference+32, reference)
        self.assertEqual(result["temporal_rmse"], [0, 0])
        self.assertEqual(result["frame_rmse"], [32, 32, 32])


if __name__ == "__main__":
    unittest.main()
