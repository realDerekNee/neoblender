import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from command_windows import audit


class TestWindows(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        ticket = self.base / "tickets/test-candidate"
        ticket.mkdir(parents=True)
        self.lease = ticket / "lease.json"
        self.log = ticket / "post.log"
        self.log.write_text(
            "NB_REVIEW_DEVICE rt=1 limit_ms=100 name=Test Device registry=42\n"
            "NB_REVIEW_STAGE i=10 label=instanced-blas-11 ms=125.000000\n"
            "NB_REVIEW_CLOCK pid=9 i=10 start=1.0 end=1.125 completed_ns=1125500000\n"
            "NB_REVIEW_LIMIT ms=125.000000 status=4\n")
        cmd = dict(pid=8, rc=1, log=self.log.name)
        self.lease.write_text(json.dumps(dict(ticket=ticket.name, valid=False, held=1, competitors=[],
            commands=[cmd], files={self.log.name: hashlib.sha256(self.log.read_bytes()).hexdigest()})))
        (self.base / "summary.json").write_text(json.dumps(dict(scene="scene", revision="test", status="stopped",
            stop=dict(ticket=ticket.name, sha256=hashlib.sha256(self.lease.read_bytes()).hexdigest()))))
        self.track = self.base / "test-candidate.jsonl"
        self.sample = dict(kind="sample", registry=42, utilization=92, begin=dict(uptime_ns=950000000),
                           end=dict(uptime_ns=1150000000),
                           clients=[dict(creator=name, pid=pid, lastSubmittedTime=stamp) for name,pid,stamp in (
                               ("Finder", 8, 1100000000), ("parent", 9, 1100000000), ("ffmpeg", 12, 1125000001),
                               ("Google Chrome Helper", 11, 1001000000), ("WindowServer", 3, 999999999))])
        self.track.write_text(json.dumps(self.sample))

    def test_only_observed_foreign_submissions(self):
        result = audit(self.base)
        self.assertEqual(result["stop"]["submissions_ms"], {"Chrome": [1.0]})
        self.assertEqual(result["stop"]["i"], 10)

    def test_rejects_changed_data(self):
        for path in (self.log, self.lease):
            original = path.read_bytes()
            path.write_bytes(original+b" ")
            with self.assertRaises(ValueError):
                audit(self.base)
            path.write_bytes(original)

    def test_device_and_clock_must_match(self):
        for change in (dict(registry=29), dict(end=dict(uptime_ns=1124999999))):
            self.track.write_text(json.dumps(dict(self.sample, **change)))
            with self.assertRaises(ValueError):
                audit(self.base)
