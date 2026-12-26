"""Offline-only checks. No Blender, Metal, FIFO or desktop observations."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import reuse_controls as rc
from plan import digest, write
import products

GPU = ["Apple M5 Max (GPU - 40 cores)"]
LABEL = "monster-000-1-candidate"
LOG = """NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Apple M5 Max registry=42
NB_REVIEW_POLICY audit_ms=100 hard_ms=250
NB_REVIEW_STAGE i=2 label=instanced-blas-11 ms=125.000000
NB_REVIEW_CLOCK pid=9 i=2 start=1.000000000 end=1.125000000 completed_ns=1125500000
NB_REVIEW_SLOW i=2 ms=125.000000
NB_REVIEW_COMMANDS count=5 peak_ms=125.000000 submitted=5
NB_REVIEW_AUDIT slow=1
{"first_ms": 10, "frame": 0, "glass_samples": 0}
"""


def meta():
    return dict(ticket=LABEL, limit_s=570, held=1, take=1, end=2, device=False, events=[],
                device_streak=0, valid=True, competitors=[], observed_command_ms=125,
                commands=[dict(rc=0, start=1, end=2, flags=rc.s.FLAGS, log="post.log")])


class Audit(unittest.TestCase):
    def test_only_opt_in_visual_admits_slow(self):
        for fn, args in [(rc.p.guard, (1, GPU)), (products.command_receipt, (GPU,))]:
            with self.assertRaises(ValueError):
                fn(LOG, *args)
            result = fn(LOG, *args, visual_audit=True)
            self.assertEqual((result["hard_ms"], result["slow"], result["peak_ms"]), (250, 1, 125))
            for source, replacement in [
                    ("NB_REVIEW_POLICY", "MISSING"), ("NB_REVIEW_SLOW", "MISSING"),
                    ("hard_ms=250", "hard_ms=251"), ("slow=1", "slow=0"),
                    ("NB_REVIEW_STAGE", "MISSING"), ("NB_REVIEW_CLOCK", "MISSING"),
                    ("i=2 ms", "i=3 ms"), ("end=1.125", "end=1.025"), ("completed_ns=1125", "completed_ns=1025"),
                    ("submitted=5", "submitted=4"), ("peak_ms=125", "peak_ms=130"),
                    ("125.000000", "250.000000"), ("rt=1", "rt=0"), ("registry=42", "registry=0"),
                    ("NB_REVIEW_AUDIT", "NB_REVIEW_BUSY\nNB_REVIEW_AUDIT"),
                    ("NB_REVIEW_AUDIT", "NB_REVIEW_LIMIT\nNB_REVIEW_AUDIT")]:
                with self.subTest(source=source), self.assertRaises(ValueError):
                    fn(LOG.replace(source, replacement), *args, visual_audit=True)

    def test_lease_is_never_relaxed_for_device_errors(self):
        with self.assertRaises(ValueError):
            rc.s.completed(meta(), False)
        rc.s.completed(meta(), False, audit_log=LOG)
        for kwargs in [dict(device=True), dict(events=["GPU failure"]), dict(held=570),
                       dict(observed_command_ms=250), dict(watchdog=True), dict(device_streak=1)]:
            with self.assertRaises(ValueError):
                rc.s.completed(dict(meta(), **kwargs), False, audit_log=LOG)
        with self.assertRaises(ValueError):
            rc.s.completed(meta(), False, audit_log=LOG.replace("slow=1", "slow=0"))

    def test_zero_slow_still_requires_the_policy(self):
        log = "\n".join(line for line in LOG.splitlines() if not any(
            s in line for s in ("STAGE", "CLOCK", "SLOW"))).replace("slow=1", "slow=0").replace("125.", "5.")
        self.assertEqual(rc.p.guard(log, 1, GPU, visual_audit=True)["slow"], 0)
        with self.assertRaises(ValueError):
            rc.p.guard(log.replace("POLICY", "policy"), 1, GPU, visual_audit=True)

    def test_slow_window_must_be_covered_by_the_guard(self):
        proof = rc.p.visual_receipt(LOG)
        rc.p.check_peak(125, proof)
        for ms in (0, 126, 250):
            with self.assertRaises(ValueError):
                rc.p.check_peak(ms, proof)
        with self.assertRaises(ValueError):
            rc.s.SingleWorker(None, False, visual_audit=True)


class Reuse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_preserve_verified_input_and_refuse_reuse(self):
        src = self.base / "src"
        src.mkdir()
        member = src / "file"
        member.write_bytes(b"old")
        sha = digest(member)
        dest = self.base / "dest"
        rc.copy_checked(member, dest, sha)
        dest.write_bytes(b"changed")
        self.assertEqual(member.read_bytes(), b"old")
        with self.assertRaises((ValueError, FileExistsError)):
            rc.copy_checked(member, dest, sha)
        with self.assertRaises(ValueError):
            rc.copy_checked(member, self.base / "bad", "0" * 64)
        (src / "link").symlink_to(member)
        for name in ("link", "../src/file", str(member)):
            with self.assertRaises(ValueError):
                rc.member(src, name)
        self.assertEqual(rc.member(src, "file"), member)

    def test_never_select_old_candidate(self):
        rev = "1" * 40
        receipt = dict(binary=dict(sha256="2" * 64), revision=rev)
        rc.fresh(receipt, "3" * 64)
        with self.assertRaises(ValueError):
            rc.fresh(receipt, "2" * 64)
        with self.assertRaises(ValueError):
            rc.fresh(dict(receipt, revision=rc.REVISION), "3" * 64)

    @unittest.skipUnless(rc.sys.platform == "darwin", "APFS clonefile")
    def test_isolated_geometry(self):
        src = self.base / "input.bin"
        dest = self.base / "copy.bin"
        src.write_bytes(b"original")
        rc.copy_checked(src, dest, digest(src), geometry=True)
        self.assertFalse(src.samefile(dest))
        dest.write_bytes(b"updated")
        self.assertEqual(src.read_bytes(), b"original")

    def test_stops_preserve_true_failures_over_pressure(self):
        ticket = self.base / "tickets" / LABEL
        ticket.mkdir(parents=True)
        self.assertEqual(rc.stopped(self.base, Exception())["kind"], "preflight")
        log = ticket / "post.log"
        for marker, kind in [("", "pressure_stop"), ("NB_REVIEW_LIMIT", "gpu_failure"),
                             ("GPU failed", "gpu_failure")]:
            log.write_text("NB_REVIEW_BUSY GPU is busy\n" + marker)
            m = dict(meta(), valid=False, files={log.name: digest(log)})
            m["commands"][0]["rc"] = 96
            write(ticket / "lease.json", m)
            result = rc.stopped(self.base, Exception())
            self.assertEqual(result["kind"], kind)
            self.assertFalse(result["replay"])

    def test_no_replay_or_source_overlap_even_offline(self):
        source, inputs, fresh = (self.base / name for name in ("source", "inputs", "fresh"))
        source.mkdir()
        inputs.mkdir()
        (fresh / "monster/capture").mkdir(parents=True)
        for batch in (source, inputs / "nested", fresh):
            with patch.object(rc.sys, "argv", ["run", "--scene", "monster", "--inputs", str(inputs),
                    "--batch", str(batch), "--source", str(source), "--offline"]), \
                    patch.object(rc, "CONTEXT", source), patch.object(rc, "control") as control:
                with self.assertRaisesRegex(ValueError, "never replay"):
                    rc.main()
                control.assert_not_called()

    def test_reject_changed_old_candidate_or_gpu_error(self):
        lease = dict(meta(), observed_command_ms=None, valid=False)
        lease["commands"][0]["rc"] = 91
        log = "NB_REVIEW_LIMIT ms=125.000000 status=4\n"
        rc.prior_stop(lease, log, 125)
        for record, evidence in [(dict(lease, device=True), log), (lease, log.replace("=4", "=5")),
                                 (lease, log + "device lost"), (lease, log.replace("125", "126"))]:
            with self.assertRaises(ValueError):
                rc.prior_stop(record, evidence, 125)

    def test_single_pass_uses_fifo_no_load_gate_and_keeps_ffmpeg_only(self):
        d = self.base / "tickets" / LABEL
        d.mkdir(parents=True)
        track = self.base / (LABEL + ".jsonl")
        track.write_text('{"kind":"sample"}\n')
        log = d / "post.log"
        log.write_text(LOG)
        m = dict(meta(), commands=[], competitors=[[4, "ffmpeg"]], valid=False,
                 files={"post.log": digest(log)}, error="empty or contested ticket")

        def submit(*_):
            m.update(commands=meta()["commands"])
            raise ValueError(rc.s.CONTEST)

        @contextmanager
        def fake(label):
            self.assertEqual(label, LABEL)
            yield SimpleNamespace(meta=m, path=d, call=submit)
            write(d / "lease.json", m)
            raise ValueError(m["error"])

        with patch.object(rc.p, "studio_fifo"), patch.object(rc.p.CheckedQueue, "take", side_effect=fake) as fifo, \
                patch.object(rc.s, "Monitor", return_value=nullcontext()) as monitor, \
                patch.object(rc.s, "load_percent", side_effect=AssertionError):
            q = rc.VisualQueue(self.base, self.base)
            q.report = dict(phase="capture", visual_audit=True, scene="monster", tickets={})
            with q.take(LABEL) as worker:
                self.assertEqual(worker.call("post", [], {}), LOG)
            self.assertTrue(q.report["tickets"][LABEL]["contested"])
            self.assertEqual(q.report["tickets"][LABEL]["observations_sha256"], digest(track))
            monitor.assert_called_once_with(self.base / (LABEL + ".jsonl"), interval=.15)
            for bad in (LABEL, LABEL.replace("candidate", "cycles")):
                with self.assertRaises(ValueError), q.take(bad):
                    self.fail()
            fifo.assert_called_once_with(LABEL)


if __name__ == "__main__":
    unittest.main()
