"""Offline regression tests. All renderer records in this file are synthetic."""
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import noise_table as nt


def one(hot, noise):
    return {"cycles_ms": hot, "neo_ms": 1, "neo": {"noise_pct": 1}, "cycles": {"noise_pct": noise}}


class Formula(unittest.TestCase):
    def test_pair_before_median(self):
        records = {(0, s): one(h, n) for s, h, n in [(1, 9, 0.5), (2, 1, 2), (3, 2, 1)]}
        details, x = nt.paired_estimates(records, 1, [1, 2, 3], [0])
        self.assertEqual([v["estimate"] for v in details], [2.25, 4, 2])
        self.assertEqual(x, 2.25)  # ratio of medians would give 2

    def test_even_unrounded(self):
        records = {(0, s): one(h, 1) for s, h in enumerate([7, 5.6789, 4.3213, 0.1, 8, 1])}
        self.assertAlmostEqual(nt.paired_estimates(records, 1, range(6), [0])[1], 5.0001)

    def test_invalid_seed_is_not_dropped(self):
        for invalid in (0, -1, float("nan"), float("inf"), True, None):
            with self.assertRaises(ValueError):
                nt.paired_estimates({(0, 1): one(2, 1), (0, 2): one(1, invalid)}, 1, [1, 2], [0])
        with self.assertRaises(ValueError):
            nt.paired_estimates({(0, 1): one(2, 1)}, 1, [1, 2], [0])

    def test_film_duration_and_sampled_noise(self):
        records = {(f, 0): one(2, 1) if f % 10 == 0 else {"cycles_ms": 3, "neo_ms": 1}
                   for f in range(181)}
        records[180, 0] = one(2, 3)
        result = nt.paired_estimates(records, 181, [0], nt.SAMPLED)
        self.assertAlmostEqual(result[1], ((19 * 2 + 162 * 3) / 181) * ((18 + 9) / 19))
        del records[179, 0]
        with self.assertRaises(ValueError):
            nt.paired_estimates(records, 181, [0], nt.SAMPLED)


class Readback(unittest.TestCase):
    def put(self, path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.score = root / "SCORES.json"
        self.folder = root / "phone_dark"
        group, _, seeds, cap, job = nt.PLAN["phone_dark"]
        host = dict(machine="test-only")
        reg = dict(revision=nt.R27B, role="timing", host=host)
        identity = dict(host=host, revision=nt.R27B, mode="primary", cycles_protocol="test",
                        phone_check={"registration": nt.checksum(reg)})
        run = dict(**identity, freeze=nt.R27B, suite=nt.SUITE, registration=reg,
                   binaries={"examples/instanced": nt.BINARY}, film_quality_frames=nt.SAMPLED)
        self.put(root / "run.json", run)
        self.put(self.folder / "input.json", dict(run=nt.checksum(run), job=job))
        self.put(self.folder / "000/reference.json", dict(psnr={"full": {"above_floor": True}}, sha256="ref"))
        flags = dict(NB_STILL_EXACT_GUIDES="0", HB_STILL_EXACT_GUIDES="0")
        for seed in seeds:
            ticket = f"phone_dark-000-pair{seed}"
            lease = dict(valid=True, device=False, ticket=ticket, competitors=[], events=[], held=3, take=1,
                         end=4, registration=nt.checksum(reg),
                         commands=[dict(start=1, end=3, rc=0, log=k, flags=flags)
                                   for k in ("cycles.log", "native.log")])
            self.lease = root / "tickets" / ticket / "lease.json"
            self.put(self.lease, lease)
            record = dict(**one(2, 0.9), seed=seed, ticket=ticket, frame=0, fresh=True, timing_only=False,
                          reference_ok=True, sha256=["n", "c", "ref"], linear=False, max_command_ms=30,
                          neo_frames=[1700, 1, 1], cycles_frames=[70, 2, 2], crops=[{"passed": False}])
            self.put(self.folder / "000" / f"seed-{seed}.json", record)
        self.put(self.folder / "done.json", {"measurements": nt.measurements(self.folder)})
        row = dict(scene="phone_dark", group=group, quality=False, ratio=None, reason="linear, detail",
                   timed_frames=1, pairs=3, quality_frames=[0], quality_pairs=3, timed_cap=cap, ref_failed=0,
                   budget=dict(violations=[]), linear=0, joint=0, boxes=3, cycles_hot=2, neo_hot=1)
        self.put(self.score, dict(**identity, scenes=[row]))

    def test_failed_detail_stays_failed(self):
        doc = nt.build(self.score)
        row = doc["scenes"][0]
        self.assertAlmostEqual(row["estimate"], 1.62)
        self.assertFalse(row["quality"])
        self.assertIsNone(row["ratio"])
        self.assertEqual(row["reason"], "linear, detail")
        for fmt in ("markdown", "csv", "json"):
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                nt.render(doc, fmt)
            self.assertIn(nt.LABEL, buffer.getvalue())
            if fmt == "csv":
                self.assertIn("未过", list(csv.reader(io.StringIO(buffer.getvalue())))[1])
            if fmt == "json":
                self.assertEqual(json.loads(buffer.getvalue()), doc)

    def test_wrong_trial_and_registration(self):
        with self.assertRaises(ValueError):
            nt.build(self.score, trial=True)
        doc = nt.load(self.score)
        doc["host"]["machine"] = "other"
        self.put(self.score, doc)
        with self.assertRaises(ValueError):
            nt.build(self.score)

    def test_changed_evidence_or_ticket(self):
        for flag, v in (("device", True), ("valid", False), ("observed_command_ms", 100), ("held", 570), ("events", ["fault"])):
            lease = nt.load(self.lease)
            self.put(self.lease, {**lease, flag: v})
            self.assertIsNone(nt.build(self.score)["scenes"][0]["estimate"])
            self.put(self.lease, lease)
        self.put(self.folder / "000/seed-365.json", {})
        self.assertIsNone(nt.build(self.score)["scenes"][0]["estimate"])

    def test_standalone_summary_is_not_enough(self):
        loose = self.score.parent / "summary" / "SCORES.json"
        self.put(loose, nt.load(self.score))
        with self.assertRaisesRegex(ValueError, "只含汇总值"):
            nt.build(loose)

    def test_reference_and_budget(self):
        doc = nt.load(self.score)
        row = doc["scenes"][0]
        for fields in (dict(ref_failed=1), dict(neo_hot=3), dict(joint=1),
                       dict(budget={"violations": [{"ticket": "phone_dark-000-pair365"}]})):
            self.put(self.score, {**doc, "scenes": [{**row, **fields}]})
            self.assertIsNone(nt.build(self.score)["scenes"][0]["estimate"])


if __name__ == "__main__":
    unittest.main()
