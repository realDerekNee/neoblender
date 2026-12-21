import unittest

from audit import coverage, decode, events
from pairs import compare


class MeasurementTests(unittest.TestCase):
    def test_completion_order_does_not_trim_intervals(self):
        records = list(events([
            "B\t0\t0\tprepare\t", "B\t1\t0\twave 0 0 3 4 25\t",
            "E\t1\t4\t1.01\t1.04", "E\t0\t4\t1.00\t1.05",
        ]))
        self.assertEqual([r["gpu_ns"] for r in records], [50_000_000, 30_000_000])
        self.assertEqual(coverage(records, 10, 4, 1), 1)

    def test_missing_and_failed_completions_cannot_pass(self):
        submit = "B\t0\t0\tprepare\t"
        done = "E\t0\t4\t2\t3"
        for records in ([submit], [submit, done, done], [submit, "E\t0\t5\t2\t3"],
                        [submit, "E\t0\t4\t2\t2"], [submit, "E\t0\t4\t3\t2"], [submit, "E\t0\t4\t0\t0"]):
            with self.subTest(records=records), self.assertRaises(ValueError):
                list(events(records))

    def test_entire_missing_groups_and_unresolved_visibility(self):
        def group(index, phase=0, last=True):
            return dict(frame=0, **decode(f"instance {index} {phase} 0 7 {str(last).lower()} 0", ""))
        self.assertEqual(coverage([group(0), group(1)], 8, 7, 1, 4, 2), 2)
        for commands in ([group(0)], [group(1)], [group(0), group(2)],
                         [group(0, last=False), group(1)],
                         [group(0, last=False), group(0, 1), group(1)]):
            with self.subTest(commands=commands), self.assertRaises(ValueError):
                coverage(commands, 8, 7, 1, 4, 2)

    def test_comparison_uses_only_matching_alternating_warm_frames(self):
        common = dict(ticket='51', scene='fixture', seed=42, entry='gpu_bench',
                      size=[16, 16], spp=8, input_sha256='fixture', env={})
        runs = [dict(common, slot=i, arm=k, exe=k, ms=[1000, 10 if k == 'old' else 9])
                for i, k in enumerate(['old', 'new', 'old', 'new'])]
        self.assertEqual(compare(runs)[-1]['change_pct'], -10)
        for change in (dict(slot=0), dict(input_sha256='other'), dict(env={'NB_ADAPTIVE': '1'}),
                       dict(arm='new'), dict(exe='new'), dict(ms=[0, 1])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare([dict(runs[0], **change), *runs[1:]] if 'slot' not in change else
                        [runs[0], dict(runs[1], **change), *runs[2:]])

    def test_adaptive_max_and_packed_tail_use_actual_work(self):
        def group(i, rows):
            return dict(frame=0, **decode(f"instance {i} 0 0 {rows} true 0", ""))
        info = dict(max=8, packed_slots=2, packed_from=4,
                    histogram=[0, 0, 0, 0, 192, 0, 0, 0, 64, 0, 0])
        calls = [group(0, 16), group(1, 16), group(2, 8)]

        def check(calls):
            return coverage(calls, 16, 16, 1, 10, 2, dict(frames=[info]))

        self.assertEqual(check(calls), 3)
        with self.assertRaises(ValueError):
            check(calls[:2])
        info["packed_slots"] = 1
        with self.assertRaises(ValueError):
            check(calls)
        info["packed_slots"] = 0
        self.assertEqual(check([group(i, 16) for i in range(4)]), 4)
        info["histogram"][8] = 63
        with self.assertRaises(ValueError):
            check(calls)

    def test_resume_preserves_lanes_and_does_not_cover_the_same_row_twice(self):
        def band(start, rows, segment):
            return dict(frame=0, **decode(f"instance 0 0 {start} {rows} false {segment}", ""))
        first = band(0, 4, 0)
        tail = band(4, 3, 0)
        self.assertEqual(coverage([first, band(0, 4, 1), tail], 8, 7, 1), 1)
        for rows in ([first], [tail], [first, first], [first, band(0, 4, 2), tail],
                     [first, band(1, 4, 1), tail], [first, band(5, 2, 0)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                coverage(rows, 8, 7, 1)


if __name__ == "__main__":
    unittest.main()
