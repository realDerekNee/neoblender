"""R26 OIDN boundary and coverage tests. No real device, render or lease."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import leases
import oidn_commands as oc
import plan
import run
from still_parity import OIDN


def window(call, ns, pid=22, **changes):
    row = dict(pid=pid, call=call, command=3, count=5, max_ns=ns, valid=True)
    row.update(changes)
    return "NB_OIDN_COMMANDS " + json.dumps(row)


def limit(call, ns, pid=22, index=3):
    return "NB_OIDN_LIMIT " + json.dumps(dict(pid=pid, call=call, command=index, ns=ns))


class Peaks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.name = "monster-000-pair71"

    def receipt(self, rows, *, suffix="", markers=3, post=None):
        folder = self.out / "tickets" / (self.name + suffix)
        folder.mkdir(parents=True, exist_ok=True)
        tag = "native.log" if post is None else "post.log"
        if post is not None:
            plan.write(folder / "post.json", post)
        log = folder / tag
        log.write_text("\n".join([OIDN] * markers + rows) + "\n")
        doc = dict(ticket=folder.name, limit_s=570, held=4.0, observed_command_ms=12.5,
                   commands=[dict(log=tag)], files={tag: plan.digest(log)})
        plan.write(folder / "lease.json", doc)
        return folder, doc

    def test_threshold_and_source_only(self):
        self.receipt([window(i, 99_999_999) for i in (1, 2, 3)])
        budget = leases.budget(self.out, "monster")
        self.assertFalse(budget["violations"])
        self.assertEqual(budget["oidn"]["timed"]["ms"], 99.999999)
        self.receipt([window(1, 4), limit(2, 100_000_000), window(3, 7), window(2, 100_000_000)],
                     suffix="-source")
        budget = leases.budget(self.out, "monster")
        self.assertEqual(budget["metal_ms"], 12.5)
        self.assertEqual(budget["oidn"]["source"]["ms"], 100)
        self.assertEqual(budget["oidn"]["count"], 30)
        self.assertEqual(len(budget["violations"]), 1)
        self.assertTrue(budget["violations"][0]["ticket"].endswith("-source"))

    def test_early_failure_keeps_overruns_and_cannot_score(self):
        self.receipt([limit(1, 114_015_000, index=2), limit(1, 141_551_000),
                      window(1, 141_551_000), limit(2, 100_000_001), "NB_OIDN_COMMANDS {"])
        job = dict(id="monster", frames=1, cycles=32)
        (self.out / "monster").mkdir()
        plan.write(self.out / "monster/done.json", {})
        # Stand in for an otherwise passing ticket; neither its clocks nor gate change.
        ok = dict(quality=True, ratio=1.5, max_command_ms=12.5, reason="ok", neo_hot=32)
        with patch.object(run, "result", return_value=ok):
            record, = run.card(self.out, dict(development=[job], holdout=[]), "x")
        self.assertIsNone(record["ratio"])
        self.assertEqual(record["neo_hot"], 32)
        info = record["budget"]["oidn"]
        self.assertTrue(info["gaps"])
        self.assertEqual(info["timed"]["ms"], 141.551)
        self.assertEqual(len(info["over"]), 3)
        lines = []
        oc.append_report(lines, [record])
        self.assertIn("141.551000", "\n".join(lines))

    def test_composited_layers_and_ao_are_separate_calls(self):
        # Two workers, with an additional denoised AO pass on one.
        post = dict(layer_traces={"opaque": {}, "fg": dict(denoise_ao=True)})
        rows = [window(i, 1000*i, pid=p) for p, calls in ((3, 3), (9, 6)) for i in range(1, calls+1)]
        self.receipt(rows, post=post, markers=9)
        data = leases.budget(self.out, "monster")
        self.assertEqual(data["oidn"]["calls"], 9)
        self.assertEqual(data["oidn"]["timed"]["pid"], 9)
        self.assertFalse(data["violations"])
        self.receipt(rows[:-1], post=post, markers=8)
        self.assertTrue(leases.budget(self.out, "monster")["violations"])

    def test_missing_corrupt_or_duplicated_telemetry(self):
        for last in [window(3, 0), window(3, 1, valid=False), window(3, 1, command=6),
                     window(3, True), window(3, 1.5), window(2, 1), window(4, 1),
                     "NB_OIDN_COMMANDS {", ""]:
            with self.subTest(last=last):
                root, rec = self.receipt([window(1, 1), window(2, 2), last])
                self.assertTrue(oc.collect(root, rec)["issues"])
        root, rec = self.receipt([window(i, i) for i in (1, 2, 3)])
        (root / "native.log").write_text("changed")
        self.assertTrue(oc.collect(root, rec)["issues"])
        self.assertIsNone(oc.collect(root, dict(commands=[dict(log="cycles.log")])))

    def test_separate_report_for_default_and_no_false_zero(self):
        self.receipt([window(1, 114_015_000), window(2, 74_000_000), window(3, 42_000_000)])
        run.publish(self.out, plan.sequence(), dict(revision="offline"))
        sheet = (self.out / "SCORES.md").read_text()
        self.assertIn("|monster|同票|monster-000-pair71|22|1|3|114.015000|", sheet)
        self.assertIn("|film|—|—|—|—|—|0|", sheet)
        rows = plan.data(self.out / "SCORES.json")["scenes"]
        self.assertEqual(len(rows), 18)
        self.assertFalse(any(x["ratio"] for x in rows))
        self.assertIsNone(rows[0]["budget"]["oidn"]["timed"])
