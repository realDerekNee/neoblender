"""Offline focus chart tests. Fake leases synthesize all files and never launch workers."""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import adaptive72_test
import focus_stills as f
import motion_test


class Queue:
    def __init__(self, out, calls, fault):
        self.out, self.calls, self.fault = out, calls, fault

    def check_space(self):
        pass

    @contextmanager
    def take(self, label):
        path = self.out / "tickets" / label
        path.mkdir(parents=True)
        commands = []

        def call(tag, argv, env):
            argv = list(map(str, argv))
            self.calls.append((label, tag, argv))
            commands.append(dict(argv=argv, flags={k:v for k,v in env.items() if k.startswith("NB_")},
                                 log=tag+".log", rc=0, start=1+len(commands)*2, end=2+len(commands)*2))
            cpu = "--device" in argv and argv[argv.index("--device")+1] == "cpu"
            if tag.startswith("decode"):
                log = "Video: h264 (High 4:4:4 Predictive), gbrp(pc)"
                frames = np.zeros((f.N, f.H, f.W, 3), np.uint8)
                for i in range(f.N):
                    frames[i, :, :f.W//2] = 8*i
                if self.out.name == "capture":
                    for i, frame in enumerate(frames):
                        Image.fromarray(frame).save(argv[-1] % i)
                else:
                    frames.tofile(argv[-1])
            else:
                Path(argv[argv.index("--mp4")+1]).write_bytes(tag.encode())
                if tag == "native":
                    log = motion_test.fixture(cpu)
                else:
                    full = tag == "full"
                    adaptive72_test.counts(Path(env["NB_ANIM_SHUTTER_DUMP"]), 16 if full else 8)
                    log = adaptive72_test.receipt(full)
                if self.fault == label:
                    log += "NB_REVIEW_LIMIT ms=199 status=4\n"
            (path / (tag + ".log")).write_text(log)
            return log

        yield SimpleNamespace(memory=None, path=path, call=call)
        f.write(path / "lease.json", dict(ticket=label, commands=commands, take=0, end=5, held=5, limit_s=570,
                valid=True, device=False, events=[], competitors=[], device_streak=0,
                files={p.name:f.digest(p) for p in path.iterdir()}))


class FocusTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.binary = self.root / "candidate/neoblender"
        self.binary.parent.mkdir()
        self.binary.write_bytes(b"NB_REVIEW_GUARD_MS NB_REVIEW_COMMANDS NB_REVIEW_DEVICE NB_REVIEW_LIMIT")
        self.binary.chmod(0o700)
        self.batch = self.root / "batch"
        self.calls = []
        self.fault = None

    def phase(self, phase):
        args = SimpleNamespace(phase=phase, batch=self.batch, artifacts=self.root)
        queue = Queue(self.batch / "focus" / phase, self.calls, self.fault)
        with patch.object(f.motion, "studio_fifo", return_value=SimpleNamespace(Queue=lambda *a, **k:queue)), \
             patch.object(f, "CheckedQueue", return_value=queue), \
             patch.object(f.shutil, "which", return_value=str(f.SCENE)), \
             patch.object(f, "check_space"), patch("adaptive72.check_space"), patch("lens72.check_space"):
            return f.run(args)

    def test_candidate_only_and_new_tickets(self):
        capture = self.phase("capture")
        self.assertEqual(capture["status"], "captured")
        self.assertEqual(len(capture["diagnostic_rgb8"]["temporal_rmse"]), 7)
        with self.assertRaises(FileExistsError):
            self.phase("capture")
        adaptive = self.phase("adaptive")
        self.assertEqual(adaptive["count_status"], "early_stop_observed_frame_0")
        self.assertEqual(len(self.calls), 8)
        self.assertEqual(len({label for label, _, _ in self.calls}), 4)
        for _, tag, argv in self.calls:
            if not tag.startswith("decode"):
                self.assertEqual(argv[0], str(self.binary))
        for phase in ("capture", "adaptive"):
            root = self.batch / "focus" / phase
            self.assertTrue((root / "review.png").is_file())
            self.assertEqual(len(list((root / "lag").glob("*.png"))), 7)
            self.assertEqual(len(list((root / "delta-error").glob("*.png"))), 7)
        with self.assertRaises(FileExistsError):
            self.phase("adaptive")

    def test_previous_receipts_and_hashes_required(self):
        with self.assertRaises(FileNotFoundError):
            self.phase("adaptive")
        self.phase("capture")
        shot = self.batch / "focus/capture/candidate/02.png"
        shot.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "frame set"):
            self.phase("adaptive")
        self.assertEqual(len(self.calls), 4)
        self.assertFalse((self.batch / "focus/adaptive").exists())

    def test_fault_stops_before_next_worker_or_decode(self):
        self.fault = "focus-zero-full"
        self.phase("capture")
        with self.assertRaises(ValueError):
            self.phase("adaptive")
        self.assertEqual(len(self.calls), 5)
        self.assertEqual(self.calls[-1][1], "full")
        self.assertEqual(f.data(self.batch / "focus/adaptive/summary.json")["status"], "stopped")

    def test_guard_before_any_worker(self):
        self.binary.write_bytes(b"unguarded")
        with self.assertRaisesRegex(ValueError, "guard"):
            self.phase("capture")
        self.assertFalse(self.calls)

    def test_lag_and_static_color_bias(self):
        old = np.array([[0, 240], [240, 0]], np.uint8)
        ref = np.stack([old, 240-old, old, old])[..., None]
        now, flags = f.trailing(ref+10, ref)
        self.assertEqual([e["projection"] for e in now], [0, 0, None])
        self.assertFalse(flags.any())
        lag, flags = f.trailing(np.roll(ref, 1, axis=0), ref)
        self.assertEqual([e["projection"] for e in lag], [1, 1, None])
        self.assertEqual(lag[0]["previous_fraction"], 1)
        self.assertTrue(flags[:2].all())
        self.assertFalse(flags[2].any())


if __name__ == "__main__":
    unittest.main()
