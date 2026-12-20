"""Freeze a new-seed confirmation from training receipts, without reading holdout images."""

import sys
from pathlib import Path

import product_metal as pm
from paired_pacing import save
from physics_r2_report import read
from product_linear import load
from trace_breakdown import SAFE
from trace_products import seed_set

ROUNDS = (88, 89, 93)


def plan(root, rounds=ROUNDS):
    exe = pm.work / "v94/gpu_bench"
    candidates = {sc: [] for sc in SAFE}
    for n in rounds:
        d = root / f"round{n}"
        b = load(d / "batch.json")
        for r in read(d / "speed.csv"):
            if r["qualified"] != "True" and not r["mode"].startswith("old"):
                continue
            scene = r["scene"]
            matches = [
                j
                for j in b["jobs"]
                if j["scene"] == scene and j["mode"].rsplit("_", 1)[0] == r["mode"]
            ]
            assert sorted(j["seed"] for j in matches) == sorted(pm.seeds)
            flags = matches[0]["settings"]
            assert all(
                j["settings"] == flags and j["spp"] == int(r["spp"]) for j in matches
            )
            if r["qualified"] == "True":
                assert float(r["worst_pct"]) <= 6 and float(r["worst_bias_pct"]) <= 2
            old = flags.get("NB_RENDER_CORE") == "0"
            assert old == r["mode"].startswith("old")
            candidates[scene].append((n, r, matches[0], old))
    chosen = {sc: [] for sc in SAFE}
    selection = []
    for sc in SAFE:

        def add(role, entry, sc=sc):
            n, r, j, _ = entry
            key = r["mode"]
            assert all(k != key for k, _ in chosen[sc])
            chosen[sc].append((key, j))
            selection.append(
                {
                    "scene": sc,
                    "role": role,
                    "source": n,
                    "mode": key,
                    "glossy": r["glossy"],
                    "ms_on_selection": r["ms"],
                    "worst_on_selection": r["worst_pct"],
                }
            )

        for depth in ("8", "12"):
            eligible = sorted(
                [
                    item
                    for item in candidates[sc]
                    if not item[3] and item[1]["glossy"] == depth
                ],
                key=lambda entry: float(entry[1]["ms"]),
            )
            best = eligible[0]
            add("primary", best)
            # Use at most one pre-declared safety comparison per profile.
            # Never promote it silently if the primary misses a new seed.
            if float(best[1]["worst_pct"]) > 5.8:
                for other in eligible[1:]:
                    if float(other[1]["worst_pct"]) <= 5.8:
                        add("reserve", other)
                        break
        old = [x for x in candidates[sc] if x[3]]
        if 89 in rounds:
            assert len(old) == 1
            add("original", old[0])
    jobs = []
    for i, s in enumerate(seed_set(79)):
        for sc in SAFE[:: (-1) ** i]:
            for label, j in chosen[sc][:: (-1) ** i]:
                jobs.append(
                    {**j, "program": str(exe), "seed": s, "mode": f"{label}_{s}"}
                )
    assert len({(j["scene"], j["mode"]) for j in jobs}) == len(jobs)
    assert {j["seed"] for j in jobs}.isdisjoint(pm.seeds)
    return {"sha": pm.digest(exe), "selection": selection, "jobs": jobs}


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    q = plan(root)
    d = root / "round90"
    assert not (d / "batch.json").exists() and not (d / "cycles").exists()
    d.mkdir(exist_ok=True)
    save(d / "selection.csv", q["selection"])
    for item in q["selection"]:
        print(*item.values())
