"""Verify the held-out comparisons with the unmodified R6 pair reducer and frozen controls."""

import subprocess
import sys
from pathlib import Path
from statistics import median

import numpy as np
import product_metal as pm
import trace_adaptive as ta
from paired_pacing import save
from physics_r2_report import read
from product_linear import image
from trace_products import reference, seed_set


def receipts(folder, spec):
    rows = ta.tc.verify(folder, spec)
    for r in rows.values():
        assert len(r["write"]) == len(r["gross"]) == 4
        assert np.allclose(
            np.subtract(r["gross"], r["write"]),
            [r["first_ms"], *r["ms"]],
            rtol=0,
            atol=1e-8,
        )
    return rows


def report(root, n):
    assert n in (90, 93, 96)
    d = root / f"round{n}"
    audit = Path(".audit/tools-r6/bench/physics").resolve()
    for path in audit.glob("*.py"):
        assert path.read_bytes() == subprocess.check_output(
            ["git", "show", "8f882a93:bench/physics/" + path.name]
        )
    sys.path.insert(0, str(audit))
    import accept as a

    assert Path(a.__file__).resolve().parent == audit
    old = ta.config(root)
    source = receipts(root / "round70/cycles", old)
    if n == 90:
        spec = reference(root, 79)
        folder = d / "cycles"
        seeds = seed_set(79)
        for name in ("PLAN.md", "selection.csv"):
            assert (d / name).read_bytes() == subprocess.check_output(
                ["git", "show", "cd2a1669:reports/renderer-core/round90/" + name]
            )
    elif n == 96:
        import trace_sparse as sparse

        spec = sparse.reference(root)
        folder = d / "cycles"
        seeds = sparse.SEEDS
        assert (d / "PLAN.md").read_bytes() == subprocess.check_output(
            ["git", "show", "8fcfb771:reports/renderer-core/round96/PLAN.md"]
        )
    else:
        spec = old
        folder = root / "round70/cycles"
        seeds = pm.seeds
    current = receipts(folder, spec)
    assert spec["cycles"] == old["cycles"]
    assert tuple(a.SEEDS) == pm.seeds[:2]
    assert (
        spec["cycles"]["sample_clamp_direct"]
        == spec["cycles"]["sample_clamp_indirect"]
        == 0
    )
    assert spec["cycles"]["blur_glossy"] == 0 and spec["cycles"]["glossy_bounces"] == 12
    known = {(r["scene"], r["mode"], int(r["seed"])): r for r in read(d / "seed.csv")}
    out = []
    for row in read(d / "speed.csv"):
        sc = row["scene"]
        mode = row["mode"]
        left = {}
        right = {}
        cases = {}
        paired = []
        ok = True
        for i, s in enumerate(seeds):
            key = f"{sc}_{s}"
            v = known[sc, mode, s]
            assert spec["cases"][key] == {
                **old["cases"][f"{sc}_{pm.seeds[0]}"],
                "seed": s,
            }
            assert current[key]["devices"] == source[f"{sc}_{pm.seeds[0]}"]["devices"]
            assert current[key]["version"] == source[f"{sc}_{pm.seeds[0]}"]["version"]
            path = d / sc / f"{mode}_{s}"
            assert pm.digest(path / "linear.f32") == v["hash"]
            assert (path / "gpu.log").read_text().count(
                "unclamped=true filter_glossy=false"
            ) == 4
            x = image(path / "linear.f32", 1280, 720).astype(float)
            y = image(folder / (key + ".f32"), 1280, 720).astype(float)
            assert np.isfinite(x).all() and np.isfinite(y).all()
            e, raw = a.meanerr(x, y), a.nrmse(x, y)
            assert (
                abs(e - float(v["bias_pct"])) < 1e-7
                and abs(raw - float(v["raw_pct"])) < 1e-7
            )
            ok &= bool(
                abs(e) <= 2
                and raw <= 6
                and v["same_schedule"] == "True"
                and int(v["drift"]) == 0
            )
            paired.append(median(current[key]["ms"]) / float(v["ms"]))
            if i < 2:
                # The official reducer uses two fixed dictionary slots.
                # Alias only the lookup slots. The seeds in cases, source
                # paths, benchmark records and the exported CSV stay real.
                slot = f"{sc}_{a.SEEDS[i]}"
                cases[slot] = spec["cases"][key]
                left[slot], right[slot] = x, y
        profile = "product" if row["glossy"] == "8" else "physics"
        # Both transports unclamped. Passing the identical control in
        # each engine checks that the reported clamp gap is exactly zero.
        q = a.compare_pair(profile, sc, cases, left, right, left, right)
        assert q["limit_pct"] == 2 and q["clip_gap_pp"] == 0
        ok &= bool(q["passed"] and q["spatial_passed"])
        for metric, column in [
            ("nrmse_pct", "spatial_pct"),
            ("delta_pct", "bias_pct"),
            ("cycles_half_error_pct", "cy_half_pct"),
            ("neo_half_error_pct", "neo_half_pct"),
        ]:
            assert abs(q[metric] - float(row[column])) < 1e-7
        assert str(ok) == row["qualified"] and bool(row["speed"]) == ok
        historic = median(median(source[f"{sc}_{s}"]["ms"]) for s in pm.seeds)
        actual = median(median(current[f"{sc}_{s}"]["ms"]) for s in seeds)
        ms = median(float(known[sc, mode, s]["ms"]) for s in seeds)
        assert ms == float(row["ms"]) and actual == float(row["cy_ms"])
        assert not ok or abs(float(row["speed"]) - actual / ms) < 1e-9
        out.append(
            {
                "scene": sc,
                "mode": mode,
                "profile": profile,
                "neo_cap": row["spp"],
                "cycles_cap": q["spp_per_seed"],
                "pair": f"{seeds[0]} {seeds[1]}",
                "check": seeds[2],
                "pair_energy_pct": q["delta_pct"],
                "pair_linear_pct": q["nrmse_pct"],
                "all_qualified": ok,
                "cycles_r70_ms": historic,
                "cycles_current_ms": actual,
                "neo_ms": ms,
                "vs_fixed_r70": historic / ms if ok else "",
                "vs_current": actual / ms if ok else "",
                "min_seed_ratio": min(paired) if ok else "",
                "max_seed_ratio": max(paired) if ok else "",
            }
        )
    save(d / "verified.csv", out)
    print(
        n,
        len(out),
        "R6 reduced, verified",
        sum(x["all_qualified"] for x in out),
        "passed",
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
