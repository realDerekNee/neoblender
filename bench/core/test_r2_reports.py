"""Independently reconstruct the published Metal comparisons without a GPU or packages."""

import csv
import json
import math
import struct
import unittest
import zipfile
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "reports/renderer-core"


def table(folder, name):
    with (folder / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(
    ROOT.is_dir(), "reports/renderer-core stays on explore/renderer-integrated: git checkout 9ef956ac -- reports/renderer-core"
)
class Reports(unittest.TestCase):
    def test_actual_frames_and_calls(self):
        folder = ROOT / "round60"
        rows = table(folder, "matched.csv")
        self.assertEqual(len(rows), 9)
        self.assertEqual(len({row["scene"] for row in rows}), 9)
        self.assertEqual(sum(row["qualified"] == "True" for row in rows), 7)
        with zipfile.ZipFile(folder / "evidence.zip") as z:

            def read(name):
                return json.loads(z.read("paired/" + name + ".json"))

            self.assertLess(read("lease")["seconds"], 600)
            plan = read("cycles/plan")
            self.assertEqual(len(plan["cases"]), 18)
            self.assertFalse(plan["cycles"]["use_denoising"])
            self.assertFalse(plan["cycles"]["use_adaptive_sampling"])
            modes = ("old", "neo", "fast", "cycles")
            records = {name: read(name + "/actual") for name in modes}
            self.assertEqual(read("fast/settings")["NB_CORE_BUNDLE"], "1")
            self.assertEqual(read("old/settings")["NB_RENDER_CORE"], "0")
            for row in rows:
                scene = row["scene"]
                seeds = (233, 9941)
                sums, times = {}, {}
                for mode in modes:
                    calls = []
                    frames = []
                    for seed in seeds:
                        key = f"{scene}_{seed}"
                        spec = plan["cases"][key]
                        self.assertEqual(spec["seed"], seed)
                        entry = records[mode][key]
                        if mode == "cycles":
                            self.assertTrue(entry["devices"])
                            self.assertEqual(
                                entry["settings"],
                                {
                                    **plan["cycles"],
                                    "samples": spec["spp"],
                                    "seed": seed,
                                },
                            )
                            self.assertEqual(len(entry["gross"]), 4)
                            self.assertEqual(len(entry["write"]), 4)
                            self.assertEqual(
                                entry["ms"],
                                [
                                    g - w
                                    for g, w in zip(
                                        entry["gross"][1:], entry["write"][1:]
                                    )
                                ],
                            )
                        else:
                            self.assertEqual(
                                (
                                    entry["device"],
                                    entry["denoiser"],
                                    entry["spp"],
                                    entry["seed"],
                                ),
                                ("metal", "none", spec["spp"], seed),
                            )
                        self.assertEqual(len(entry["ms"]), 3)
                        self.assertTrue(
                            all(math.isfinite(x) and x > 0 for x in entry["ms"])
                        )
                        calls.append(median(entry["ms"]))
                        raw = z.read(f"paired/{mode}/{key}.f32")
                        if mode == "fast":
                            for other in ("shade", "fast2", "shade2"):
                                self.assertEqual(
                                    raw, z.read(f"paired/{other}/{key}.f32")
                                )
                        frames.append(
                            struct.unpack(f"<{spec['w'] * spec['h'] * 3}f", raw)
                        )
                    sums[mode] = [a + b for a, b in zip(*frames)]
                    times[mode] = sum(calls) / len(seeds)
                for mode, column in zip(
                    modes, ("old_ms", "base_ms", "optimized_ms", "cycles_ms")
                ):
                    self.assertAlmostEqual(times[mode], float(row[column]), places=9)
                ref = sums["cycles"]
                qualified = True
                for name in ("fast", "old", "neo"):
                    image = sums[name]
                    energy = 100 * (math.fsum(image) / math.fsum(ref) - 1)
                    spatial = 100 * math.sqrt(
                        math.fsum((a - b) ** 2 for a, b in zip(image, ref))
                        / math.fsum(v * v for v in ref)
                    )
                    if name == "fast":
                        self.assertAlmostEqual(
                            spatial, float(row["nrmse_pct"]), places=8
                        )
                        self.assertAlmostEqual(
                            energy, float(row["delta_pct"]), places=8
                        )
                    bound = 5 if scene in ("port2", "port60", "bounce") else 2
                    qualified &= spatial <= 6 and abs(energy) <= bound
                self.assertEqual(row["qualified"] == "True", qualified)
                for mode in ("cycles", "old"):
                    ratio = row[mode + "_over_opt"]
                    if qualified:
                        self.assertAlmostEqual(
                            float(ratio), times[mode] / times["fast"], places=10
                        )
                    else:
                        self.assertEqual(ratio, "")

    def test_product_receipts(self):
        d = ROOT / "round61"
        samples = table(d, "checks.csv")
        summary = table(d, "speed.csv")
        self.assertEqual((len(samples), len(summary)), (54, 18))
        with zipfile.ZipFile(d / "evidence.zip") as z:
            self.assertLess(json.loads(z.read("lease.json"))["seconds"], 600)
            for r in samples:
                name = r["variant"]
                key = name + "/" + r["scene"] + "_" + r["seed"]
                actual = json.loads(z.read(key + "/actual.json"))
                log = z.read(key + "/gpu.log").decode()
                self.assertEqual(
                    (actual["device"], actual["denoiser"], actual["drift"]),
                    ("metal", "oidn-quality-metal", 0),
                )
                self.assertEqual(log.count("backoff=true"), 4)
                self.assertGreater(int(r["min_yields"]), 0)
                if name == "packed":
                    self.assertEqual(log.count("prefilter albedo=true normal=true"), 4)
                    self.assertEqual(log.count("queued 3 filters"), 4)
                for k, raw in (
                    ("total_ms", "ms"),
                    ("trace_ms", "trace"),
                    ("denoise_ms", "den"),
                ):
                    self.assertAlmostEqual(float(r[k]), median(actual[raw]), places=9)
            for r in summary:
                selected = [
                    s
                    for s in samples
                    if s["scene"] == r["scene"] and s["variant"] == r["variant"]
                ]
                self.assertEqual(
                    sorted(int(s["seed"]) for s in selected), [233, 365, 9941]
                )
                self.assertEqual(
                    float(r["ms"]), median(float(s["total_ms"]) for s in selected)
                )
                passed = all(
                    float(r[p + "spatial_pct"]) <= 6
                    and abs(float(r[p + "bias_pct"])) <= 2
                    for p in ("", "third_")
                )
                self.assertEqual(r["linear_pass"] == "True", passed)
                self.assertNotIn("cycles_over_opt", r)


if __name__ == "__main__":
    unittest.main()
