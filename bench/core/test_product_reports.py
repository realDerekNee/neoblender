"""Cross-check benchmark claims on a fresh checkout without GPU, Studio or NumPy."""

import csv
import json
import unittest
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parents[2] / "reports" / "renderer-core"
stages = sorted(
    int(p.parent.name[5:])
    for p in base.glob("round*/measurements.csv")
    if p.parent.name[5:].isdigit() and int(p.parent.name[5:]) >= 13
)


def rows(stage, name):
    path = base / f"round{stage}" / (name + ".csv")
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
        self.assertTrue(set(range(13, 25)) <= set(stages))
        for stage in stages:
            for r in rows(stage, "measurements"):
                self.assertEqual(accepted(r), r["passed"] == "True", (stage, r))

    def test_missed_seed_cannot_earn_a_speedup(self):
        for stage in stages:
            folder = base / f"round{stage}"
            if not (folder / "budget.csv").exists():
                continue
            controls = rows(26 if stage >= 26 else 13, "controls")
            self.assertTrue(all(accepted(row) for row in controls))
            control = {(r["scene"], r["engine"]): float(r["ms"]) for r in controls}
            recipe = folder / "recipe.json"
            seeds = {365, 2027, 7919} if stage == 21 else {42, 909, 175}
            if recipe.exists():
                seeds = set(json.loads(recipe.read_text())["seeds"])
            self.assertEqual(len(seeds), 3)
            trials = rows(stage, "tuned" if stage == 20 else "shared")
            summary = rows(stage, "budget")
            self.assertEqual(len(trials), 9)
            self.assertEqual({r["scene"] for r in summary}, set(targets))
            for b in summary:
                s = b["scene"]
                data = [r for r in trials if r["scene"] == s]
                self.assertEqual({int(r["seed"]) for r in data}, seeds)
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

    def test_lease_and_recovery_windows(self):
        for stage in stages:
            if stage < 22:
                continue
            leases = rows(stage, "leases")
            checked = rows(stage, "recoveries")
            self.assertTrue(leases)
            self.assertEqual({r["group"] for r in checked}, {r["group"] for r in leases})
            self.assertTrue(all(r["recovery_timestamps_inside"] == "0" for r in checked))
            for item in checked:
                self.assertGreaterEqual(item["receipt_local"], item["acquired_local"])
            for r in rows(stage, "allocation"):
                self.assertLessEqual(float(r["avg_spp"]), int(r["cap"]))
                self.assertAlmostEqual(float(r["avg_spp"]), int(r["paths"]) / 921600, places=3)
                self.assertLessEqual(float(r["to_cap_pct"]), float(r["after_pilot_pct"]))
                self.assertLessEqual(int(r["network_width"]), 1280)

    def test_shading_and_bounded_replay(self):
        pairs = rows(22, "shading")
        self.assertEqual(len(pairs), 6)
        self.assertEqual(max(int(r["raw_max"]) for r in pairs), 0)
        self.assertLessEqual(max(int(r["final_max"]) for r in pairs), 1)
        groups = rows(22, "ring")
        for incident in rows(22, "incidents"):
            y = int(incident["y"])
            runs = [r for r in groups if int(r["y"]) == y]
            self.assertEqual(sum(int(r["paths"]) for r in runs), int(incident["camera_paths"]))
            cursor = int(incident["begin_inclusive"])
            for row in runs:
                self.assertEqual(int(row["start"]), cursor)
                cursor = int(row["stop"])
                self.assertTrue(all(int(v) == 0 for k, v in row.items() if k.startswith("bad_")))
            self.assertEqual(cursor, int(incident["end_exclusive"]))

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
