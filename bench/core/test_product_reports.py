"""Cross-check benchmark claims on a fresh checkout without GPU, Studio or NumPy."""

import csv
import unittest
from pathlib import Path
from statistics import median


def rows(stage, name):
    path = (
        Path(__file__).resolve().parents[2] / "reports" / "renderer-core" / f"round{stage}" / (name + ".csv")
    )
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


targets = {r["scene"]: r for r in rows(13, "classic") if r["setting"] == "nb_auto" and r["spp"] == "128"}
fields = ("psnr", "ssim", "edge_db")


def accepted(r):
    target = targets[r["scene"]]
    return all(float(r[k]) >= float(target[k]) for k in fields)


class ProductChecks(unittest.TestCase):
    def test_measurements_use_fixed_gates(self):
        self.assertEqual(set(targets), {"phone_dark", "speaker_light", "perfume_glass"})
        for r in rows(13, "controls"):
            self.assertTrue(accepted(r))
        for stage in range(13, 22):
            for r in rows(stage, "measurements"):
                self.assertEqual(accepted(r), r["passed"] == "True", (stage, r))

    def test_missed_seed_cannot_earn_a_speedup(self):
        control = {(r["scene"], r["engine"]): float(r["ms"]) for r in rows(13, "controls")}
        for stage in (16, 19, 20, 21):
            trials = rows(stage, "tuned" if stage == 20 else "shared")
            summary = rows(stage, "budget")
            self.assertEqual(len(trials), 9)
            self.assertEqual({r["scene"] for r in summary}, set(targets))
            for b in summary:
                s = b["scene"]
                data = [r for r in trials if r["scene"] == s]
                self.assertEqual(
                    {int(r["seed"]) for r in data}, {365, 2027, 7919} if stage == 21 else {42, 909, 175}
                )
                t = median(float(r["ms"]) for r in data)
                self.assertEqual(float(b["median_total_ms"]), t)
                ok = sum(accepted(r) for r in data)
                self.assertEqual(int(b["passed"]), ok)
                self.assertAlmostEqual(
                    float(b["both_10x_ms"]), min(control[s, "classic"], control[s, "cycles"]) / 10, places=4
                )
                for engine in ("classic", "cycles"):
                    value = b["vs_" + engine]
                    self.assertEqual(float(b[engine + "_ms"]), control[s, engine])
                    if ok < len(data):
                        self.assertEqual(value, "")
                    else:
                        self.assertEqual(float(value), round(control[s, engine] / t, 3))

    def test_short_pilot_and_routing(self):
        for r in rows(20, "allocation"):
            if r["scene"] == "speaker_light":
                self.assertEqual((int(r["pilot"]), int(r["cap"])), (8, 80))
                self.assertLess(float(r["avg_spp"]), 26)
        routes = {r["mode"]: r for r in rows(13, "split")}
        self.assertEqual(routes["auto"]["actual"], "wavefront")
        self.assertEqual(routes["fused"]["actual"], "fused")
        self.assertLessEqual(max(int(r["peak"]) for r in routes.values()), 1)
        failed = next(r for r in rows(13, "pacing") if r["spp"] == "8192")
        self.assertEqual(failed["clean"], "False")
        self.assertEqual(failed["first_s"], "")


if __name__ == "__main__":
    unittest.main()
