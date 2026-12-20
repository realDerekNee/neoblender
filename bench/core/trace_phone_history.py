"""Reconcile the locked 27-frame target against all historical, time-matched Cycles films.

This does not produce a same-ticket speed measurement.
"""

import sys
from pathlib import Path
from statistics import median

import product_metal as pm
from paired_pacing import save
from physics_r2_report import read
from product_linear import load
from trace_stable import baseline


def historical(root):
    d = root / "round156"
    hot = read(d / "hot.csv")
    quality = read(d / "quality.csv")
    records = []
    controls = {}
    for replay in (142, 143, 144):
        before = baseline(root, replay)["cycles_baseline"]
        orig = before["round"]
        assert not before["same_lease"]
        times = load(root / f"round{orig}/cycles/actual.json")
        for name, item in times.items():
            seed = name.split("_")[-1]
            assert name == f"phone_dark_{seed}" and seed not in controls
            h = pm.digest(root / f"round{replay}/cycles/{name}.f32")
            assert h == before["sha256"][name + ".f32"]
            assert len(item["ms"]) == 3
            controls[seed] = (orig, median(item["ms"]), h)
    assert len(controls) == 9
    for mode in ("refOld", "refSupport"):
        for seed, (orig, ref, h) in controls.items():
            values = [
                float(a["ms"]) for a in hot if a["mode"] == mode and a["seed"] == seed
            ]
            cross = [a for a in quality if a["mode"] == mode and a["seed"] == seed]
            assert (
                len(values) == 3
                and len(cross) == 9
                and all(a["pass"] == "True" for a in cross)
            )
            assert {a["target"] for a in cross} == controls.keys()
            records.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "neo_ms": median(values),
                    "slowest": max(values),
                    "budget_pass": sum(a <= 100.7 for a in values),
                    "worst_linear": max(float(a["nrmse"]) for a in cross),
                    "historical_round": orig,
                    "cycles128_ms": ref,
                    "historical_ratio": ref / median(values),
                    "same_ticket": False,
                    "control": h,
                }
            )
        part = [r for r in records if r["mode"] == mode]
        print(
            mode,
            [
                (
                    q,
                    round(min(r[q] for r in part), 3),
                    round(median(r[q] for r in part), 3),
                    round(max(r[q] for r in part), 3),
                )
                for q in ["historical_ratio", "neo_ms", "cycles128_ms"]
            ],
        )
    save(d / "historical.csv", records)


if __name__ == "__main__":
    historical(Path(sys.argv[1]).resolve())
