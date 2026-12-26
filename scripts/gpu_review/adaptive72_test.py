"""Offline synthetic first-frame evidence and CLI receipts, no hardware access."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import adaptive72 as audit


W, H, N = audit.W, audit.H, audit.N


def counts(folder, stop):
    plane = np.zeros((H, W, 4), "<f4")
    plane[:, :, 3] = 16
    plane[0, :10, 3] = stop
    for key in ("a", "n", "c"):
        plane.tofile(folder / f"{key}.f32")


def receipt(full):
    d = dict(width=W, height=H, frames=N, frame_range=[0, N-1], requested_spp=16, gpu=True,
             gpu_pipeline_slots=1, cpu_frames=0, sample_reuse_frames=0, static_reuse_frames=0,
             single_frame_gpu_frames=0, denoiser="metal-nn", uniform_spp=16 if full else None,
             full_spp_frames=N if full else 0, timing=dict(trace_gpu_ms=10, denoise_post_gpu_ms=2))
    cli = dict(schema="neoblender-cli-v1", ok=True, artifacts=[dict(kind="mp4", details=d)])
    diag = f"nb: verified {W*H} pixels at 16 fresh spp\n" * N if full else ""
    return ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple GPU registry=123\n"
            + diag + json.dumps(cli) + "\nNB_REVIEW_COMMANDS count=4 peak_ms=2.333 submitted=4\n")


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_float4_w_only(self):
        counts(self.root, 8)
        evidence = audit.count_evidence(self.root)
        self.assertEqual(evidence["observed_frames"], [0])
        self.assertEqual(evidence["early_pixels"], 10)
        self.assertEqual(evidence["histogram"], {"4": 0, "8": 10, "12": 0, "16": W*H-10})
        counts(self.root, np.nan)
        self.assertFalse(audit.count_evidence(self.root)["observed_frames"])
        (self.root / "a.f32").write_bytes(b"x")
        self.assertFalse(audit.count_evidence(self.root)["observed_frames"])

    def test_not_verified_from_flags(self):
        full = dict(count_plane=dict(early_pixels=0), verified_full_frames=N, details=audit.movie_details(receipt(True)))
        rows = dict(full=full, adaptive=dict(full))
        self.assertEqual(audit.classify(rows), "adaptive_dispatch_unverified")
        rows["adaptive"].update(verified_full_frames=0, details=audit.movie_details(receipt(False)))
        self.assertEqual(audit.classify(rows), "no_early_stop_observed")
        rows["adaptive"].update(count_plane={})
        self.assertEqual(audit.classify(rows), "adaptive_counts_unavailable")
        rows["adaptive"].update(count_plane=dict(early_pixels=10))
        full["verified_full_frames"] -= 1
        self.assertEqual(audit.classify(rows), "full_budget_unverified")

    def test_synthetic_pair(self):
        out = self.root / "result"
        out.mkdir()
        folder = out / "tickets"
        folder.mkdir()
        (self.root / "candidate").mkdir()
        (self.root / "candidate/neoblender").write_bytes(
            b"NB_REVIEW_GUARD_MS NB_REVIEW_DEVICE NB_REVIEW_COMMANDS NB_REVIEW_LIMIT")
        args = SimpleNamespace(artifacts=self.root, out=out, scene="adaptive")
        calls = []

        def call(tag, argv, env):
            full = env["NB_ANIM_ADAPTIVE"] == "0"
            self.assertEqual(env["NB_REVIEW_GUARD_MS"], "100")
            for key in ("NB_ANIM_GPU_POST", "NB_ANIM_PIPELINE", "NB_ANIM_TEMPORAL_REUSE"):
                self.assertEqual(env[key], "0")
            if tag.startswith("decode-"):
                movie = np.zeros((N, H, W, 3), np.uint8)
                if not full:
                    movie[1, :, :, :] = 10
                movie.tofile(argv[-1])
                return "Video: h264 (High), gbrp"
            calls.append(tag)
            self.assertEqual(argv[argv.index("--shutter")+1], "0")
            self.assertNotIn("--no-denoise", argv)
            self.assertEqual(env["NB_ANIM_ADAPTIVE"], "0" if tag == "full" else "0.01")
            counts(Path(env["NB_ANIM_SHUTTER_DUMP"]), 16 if full else 8)
            Path(argv[argv.index("--mp4")+1]).write_bytes(b"fixture")
            return receipt(full)

        report = dict(rows={})
        with patch.object(audit, "CheckedQueue") as q, patch.object(audit, "check_space"), \
                patch("lens72.check_space"), patch.object(audit.os, "access", return_value=True), \
                patch.object(audit.shutil, "which", return_value=__file__):
            q.return_value.take.return_value = nullcontext(SimpleNamespace(path=folder, call=call))
            audit.run(args, report)
            q.return_value.take.assert_called_once()
        self.assertEqual(calls, ["full", "adaptive"])
        self.assertEqual(report["status"], "early_stop_observed_frame_0")
        self.assertEqual(report["comparison_rgb8"]["temporal_rmse"], [10, 10, 0, 0, 0, 0, 0])
        self.assertEqual(len(list((out / "delta_x4").glob("*.png"))), 7)


if __name__ == "__main__":
    unittest.main()
