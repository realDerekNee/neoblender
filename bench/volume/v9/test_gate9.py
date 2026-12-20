"""Regression checks on synthetic peak lists and the frozen R8 outputs."""

import unittest
from border9 import boxes, extend, highlight_band
from gate9 import base8, native, pair, np, order, sites, summary


class GateTest(unittest.TestCase):
    def test_one_to_one(self):
        a = np.array([[0, 0], [1, 0], [77, 0]])
        b = np.array([[0, 0], [77, 1], [5, 5]])
        self.assertEqual(pair(a, b, 1).tolist(), [[0, 0], [2, 1]])

    def test_reject_short_and_duplicate(self):
        rows = [dict(scene="phone", frame=i, numeric=True, margin_detail=0) for i in order]
        self.assertTrue(summary(rows)["passed"])
        self.assertFalse(summary(rows[1:])["passed"])
        with self.assertRaises(AssertionError):
            summary([rows[0]] + rows)

    def test_location_gate_rejects_correct_count_at_wrong_positions(self):
        rows = [
            dict(
                scene="perfume",
                frame=i,
                numeric=True,
                margin_detail=0,
                local=True,
                glints=46,
                ref_glints=46,
                matches=24,
                repeat_matches=20,
            )
            for i in order
        ]
        self.assertFalse(summary(rows)["passed"])
        for r in rows:
            r["matches"] = 25
        self.assertTrue(summary(rows)["passed"])
        next(r for r in rows if r["frame"] == sites[0])["local"] = False
        self.assertFalse(summary(rows)["passed"])

    def test_detect_isolated_vs_cluster(self):
        clean = np.full((600, 800, 3), 0.25, dtype=np.float32)
        raw = clean.copy()
        raw[123, 456] = 100
        self.assertEqual(boxes(raw, clean), [])
        raw[154:200, 455] = 50
        groups = boxes(raw, clean)
        self.assertEqual(len(groups), 1)
        x, y, u, v = groups[0]
        self.assertTrue(x < 455 < u and y < 154 < 200 < v)
        self.assertTrue(np.all(highlight_band(clean) == 0))
        dst = clean.copy()
        extend(dst, raw[y:v, x:u], groups[0])
        np.testing.assert_array_equal(dst, raw)

    @unittest.skipUnless((base8 / "pilot/take/perfume/cost.jsonl").exists(), "local R8 fixture")
    def test_original_reference_counts(self):
        z, _ = native("perfume", base8 / "pilot/take/perfume")
        self.assertEqual((z["glints"], z["hits"], z["ref"], z["repeat"]), (110, 67, 138, 31))
        self.assertTrue(z["passed"])


if __name__ == "__main__":
    unittest.main()
