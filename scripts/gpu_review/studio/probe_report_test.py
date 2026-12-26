"""Pure fixture tests. No device, process inventory, subprocesses or shared tickets."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import probe_report as report


def save(path, value):
    path.write_text(json.dumps(value))


class ProbeReport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        folder = self.base / "monster"
        folder.mkdir()
        self.tool = self.base / "blas_PRIVATE"
        self.tool.write_bytes(b"a fixture, never executed")
        self.packet = folder / "mask.bin"
        self.packet.write_bytes(bytes(96))
        part = dict(descriptors=[dict(triangles=1, start=64, name="PRIVATE")], sha256=report.digest(self.packet))
        meta = folder / "export.json"
        save(meta, dict(scene="monster", bytes=160, parts=dict(mask=part, sheet=part)))
        self.probe = self.base / "PRIVATE"
        self.ticket = self.probe / "tickets/probe-mask"
        self.ticket.mkdir(parents=True)
        save(self.probe / "source.json", dict(scene="monster", label="mask", vertices=part["sha256"],
              descriptors=part["descriptors"], executable=report.digest(self.tool), export=report.digest(meta)))
        self.log = self.ticket / "native.log"
        self.lease = self.ticket / "lease.json"
        self.command = dict(pid=30, argv=[str(self.tool),str(self.packet),"160","64","1","0"],
                            log="native.log", start=20.0, end=21.0, rc=91,
                            flags=dict(NB_REVIEW_GUARD_MS="100", NB_BENCH_STOP_ON_RESET="1", NB_CORE_PACED="1"))
        self.head = ("NB_REVIEW_DEVICE rt=1 limit_ms=100 name=PRIVATE registry=55\n"
                     "WORKER pid=30 uptime_ns=1000000000 realtime_ns=20000000000 length=160 offset=64\n")
        self.line = ("BUILD i=0 mode=B scratch=206144 start=1000001000 upload=1000002000 commit=1000003000 "
                     "gpu_start=1.001000000 gpu_end=1.102000000 completed=1103000000 ms=101.000000 status=4\n")
        self.guard = "NB_REVIEW_LIMIT ms=101.000000 status=4\n"
        self.fixture()
        self.monitor()

    def fixture(self, text=None):
        self.log.write_text(text or self.head + self.line + self.guard)
        save(self.lease, dict(ticket="probe-mask", pid=99, limit_s=570, held=2.0, take=19.5, end=21.5,
             commands=[self.command], valid=self.command["rc"] == 0, device=False,
             files={"native.log": report.digest(self.log)}, events=[], competitors=[]))

    def monitor(self, gap=False):
        def frame(t, n):
            def stamp(u):
                return dict(uptime_ns=u, time_ns=19_000_000_000+u)
            def client(pid):
                return dict(pid=pid, client_id=pid+10, creator="PRIVATE", api="Metal",
                            accumulatedGPUTime=n*1000, lastSubmittedTime=1_051_000_000 if n else 0)
            return dict(kind="sample", pid=99, utilization=42, registry=55,
                        begin=stamp(t), end=stamp(t+100), clients=[client(55),client(30)],
                        processes=[dict(pid=55, ppid=1, name="PRIVATE", group="chrome"),
                                   dict(pid=30, ppid=99, name="PRIVATE", group=None)])
        records = [dict(kind="start", pid=99), frame(900_000_000,0), frame(1_110_000_000,1),
                   dict(kind="stop", samples=2, gaps=int(gap))]
        (self.probe / "clients.jsonl").write_text("".join(json.dumps(r)+"\n" for r in records))

    def test_one_failure_and_only_exported_mesh(self):
        saved = self.log.read_bytes()
        report.write(self.base)
        summary = (self.base / "summary.md").read_text()
        command_csv = (self.base / "commands.csv").read_text(encoding="utf-8-sig")
        self.assertNotIn("PRIVATE", summary + command_csv)
        self.assertNotIn(str(self.base), summary + command_csv)
        self.assertIn("101.000 / 101.000 / 101.000", summary)
        rows = list(csv.DictReader(io.StringIO(command_csv)))
        first, empty = rows
        self.assertEqual((first["state"], first["duration_ms"]), ("触限停止", "101.0"))
        self.assertEqual(first["external_overlap"], "有")
        self.assertEqual(first["external_submissions_ms"], "Chrome +50.000000")
        self.assertEqual(first["clock_anchor"], "已交叉核对")
        self.assertEqual((empty["state"], empty["duration_ms"]), ("仅导出，未执行", ""))
        self.assertEqual(self.log.read_bytes(), saved)

    def test_unlaunched_ticket_has_no_clocks(self):
        self.log.unlink()
        save(self.lease, dict(ticket="probe-mask", commands=[], error="busy before first command"))
        first = report.collect(self.base)[0]
        self.assertEqual(first["state"], "排队遇忙")
        self.assertEqual(first["rows"], [])
        self.assertFalse(first["included"])
        self.lease.unlink()
        self.assertEqual(report.collect(self.base)[0]["state"], "未取得票据")

    def test_changed_hash_clock_or_worker_invalidates_summary(self):
        self.log.write_text("changed\n")
        self.assertIn("日志哈希", report.collect(self.base)[0]["reason"])
        for text in (self.head.replace("pid=30", "pid=31")+self.line+self.guard,
                     self.head+self.line.replace("1.102", "1.103")+self.guard,
                     self.head+self.line.replace("mode=B", "mode=R")+self.guard,
                     self.head+self.line+self.guard.replace("101.", "102.")):
            self.fixture(text)
            self.assertFalse(report.collect(self.base)[0]["included"])
        self.fixture()
        self.tool.write_bytes(b"wrong")
        self.assertIn("二进制", report.collect(self.base)[0]["reason"])
        self.packet.write_bytes(b"wrong")
        self.assertIn("网格", report.collect(self.base)[0]["reason"])

    def test_no_monitor_does_not_invent_a_quiet_interval(self):
        self.monitor(gap=True)
        ticket = report.collect(self.base)[0]
        self.assertTrue(ticket["included"])
        self.assertIn("缺口", ticket["reason"])
        self.assertEqual(ticket["rows"][0]["external_overlap"], "未知")

    def test_duplicate_inputs_compare_only_common_commands(self):
        t = report.collect(self.base)[0]
        other = dict(t, ticket="T02", rows=[dict(t["rows"][0], duration_ms=2.5, limited=False)] + t["rows"])
        summary = report.summary([t, other])
        self.assertIn("都执行的前 1 条", summary)
        self.assertIn("T02 为 2.500 / 2.500 / 2.500", summary)

    def test_complete_sequence(self):
        lines = [self.head]
        for i, mode in enumerate(report.ORDER):
            start = 1_000_000_000 + 2_000_000*i
            lines.append(f"BUILD i={i} mode={mode} scratch=206144 start={start} upload={start+1} commit={start+2} "
                         f"gpu_start={(start+100)/1e9:.9f} gpu_end={(start+1000100)/1e9:.9f} "
                         f"completed={start+1000200} ms=1.000000 status=4\n")
        lines.append("NB_REVIEW_COMMANDS count=34 peak_ms=1.000000 submitted=34\n")
        self.command.update(rc=0)
        self.fixture("".join(lines))
        first = report.collect(self.base)[0]
        self.assertTrue(first["included"])
        self.assertEqual(first["state"], "完成")
        self.assertEqual(len(first["rows"]),34)
        self.assertEqual(first["rows"][0]["external_overlap"], "未观测到")


if __name__ == "__main__":
    unittest.main()
