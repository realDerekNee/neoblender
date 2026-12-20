"""No scene-specific overrides, no credit for invalid or one-way speedups."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from trace_admission166 import admit, dump, pm, visible
from trace_reference168 import covered


def sample():
    seeds = [101, 203, 307, 307, 203, 101]
    rows = [
        {"pair": i, "seed": s, "order": "AB" if i % 2 == 0 else "BA", "pct": -2}
        for i, s in enumerate(seeds)
    ]
    arms = [
        dict(r, arm=a, owner=f"ticket{i}", drift=0)
        for i, r in enumerate(rows)
        for a in "AB"
    ]
    checks = [
        dict(
            a,
            controls=3,
            passes=3,
            local="True",
            rgb_pct=[0, 0, 0],
            bias_pct=0.1,
            worst_pct=0.2,
            noise_pct=4,
            min_control=4.11,
        )
        for a in arms
    ]
    return (
        {
            "pairs": 6,
            "changed_on_repeat": 0,
            "stable": "True",
            "ready": "True",
            "passes": 12,
            "tested": 12,
        },
        rows,
        arms,
        checks,
    )


class Admission(unittest.TestCase):
    def test_detail_binding(self):
        with TemporaryDirectory(dir=pm.work) as tmp:
            d = Path(tmp)
            self.assertFalse(visible(d))
            hashes = {}
            for k in (
                "cases.csv",
                "review.csv",
                "detail-1877.png",
                "detail-7937.png",
                "detail-16381.png",
            ):
                (d / k).write_text("signed " + k)
                hashes[k] = pm.digest(d / k)
            v = {"detail_200pct": True, "observations": "test only", "hashes": hashes}
            dump(d / "review.json", v)
            self.assertTrue(visible(d))
            (d / "detail-1877.png").write_text("changed")
            self.assertFalse(visible(d))

    def test_quarantine(self):
        for src in ("archive160", "rejected"):
            s, rows, arms, checks = sample()
            with self.assertRaises(ValueError):
                admit(s | {"source": src}, rows, arms, checks)
            arms[0]["source"] = src
            with self.assertRaises(ValueError):
                admit(s, rows, arms, checks)

    def test_balanced(self):
        r = admit(*sample())
        self.assertEqual(
            (r["A_successful"], r["B_successful"], r["positive_seeds"]), (18, 18, 3)
        )

    def test_insufficient(self):
        s, rows, arms, checks = sample()
        with self.assertRaises(ValueError):
            admit(s, rows, arms[:-1], checks)
        with self.assertRaises(AssertionError):
            admit(s, rows, arms, checks[1:] + checks[1:2])

    def test_spliced(self):
        s, rows, arms, checks = sample()
        arms[0]["owner"] = "wrong"
        with self.assertRaises(AssertionError):
            admit(s, rows, arms, checks)

    def test_no_vacuous_pass(self):
        for count in (0, 1, 2, 4):
            s, rows, arms, checks = sample()
            checks[0].update(controls=count, passes=count)
            with self.assertRaises(ValueError):
                admit(s, rows, arms, checks)
        s, rows, arms, checks = sample()
        for r in checks:
            r.update(controls=1, passes=1)
        self.assertEqual(
            admit(s | {"scene": "junk"}, rows, arms, checks)["ready"], "True"
        )
        with self.assertRaises(ValueError):
            admit(s | {"scene": "phone_dark"}, rows, arms, checks)

    def test_no_fallback_to_mismatched_film(self):
        with TemporaryDirectory(dir=pm.work) as tmp:
            root = Path(tmp)
            d = root / "round162/strict"
            d.mkdir(parents=True)
            (d.parent / "common.npy").write_bytes(
                b"other transport, should never be read"
            )
            self.assertFalse(covered(root))
            dump(d / "owner.json", {"from": tmp})
            dump(d / "result.json", {"samples": 8192})
            self.assertFalse(covered(root))
            dump(root / "lease.json", {"holder": 1234})
            self.assertTrue(covered(root))
            for count in (0, 128, 4096, 7936, 8191, 8193):
                dump(d / "result.json", {"samples": count})
                self.assertFalse(covered(root))

    def test_guard(self):
        for key, val in (("passes", 2), ("local", "False")):
            s, rows, arms, checks = sample()
            checks[1][key] = val
            with self.assertRaises(AssertionError):
                admit(s, rows, arms, checks)
            s.update(ready="False", passes=11)
            self.assertEqual(admit(s, rows, arms, checks)["ready"], "False")

    def test_reversal(self):
        s, rows, arms, checks = sample()
        for r in rows[1::2]:
            r["pct"] = 1
        with self.assertRaises(AssertionError):
            admit(s, rows, arms, checks)
        s.update(ready="False", stable="False")
        self.assertEqual(admit(s, rows, arms, checks)["ready"], "False")

    def test_repeats(self):
        s, rows, arms, checks = sample()
        s["changed_on_repeat"] = 1
        with self.assertRaises(AssertionError):
            admit(s, rows, arms, checks)
        s["changed_on_repeat"] = 0
        arms[1]["drift"] = "1"
        with self.assertRaises(AssertionError):
            admit(s, rows, arms, checks)


if __name__ == "__main__":
    unittest.main()
