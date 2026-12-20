"""Cross-check paired stills against all archived same-setting reference seeds. No repricing."""

import sys
from pathlib import Path

import product_metal as pm
from paired_pacing import save
from physics_r2_report import read
from product_linear import image, load
from trace_cycles import verify
from trace_portable import sums


def check(root):
    audit = Path(".audit/tools-r6/bench/physics").resolve()
    sys.path.insert(0, str(audit))
    import accept as gate

    assert Path(gate.__file__).resolve().parent == audit
    dst = root / "round105"
    prices = read(dst / "seed.csv")
    expected = {}
    records = []
    cases = []
    for i in [70, 90, 102, 104, 105]:
        folder = root / f"round{i}/cycles"
        plan = load(folder / "plan.json")
        actual = verify(folder, plan)
        for name, job in plan["cases"].items():
            if not name.startswith("phone_dark_"):
                continue
            act = actual[name]
            proof = {k: v for k, v in job.items() if k != "seed"}
            proof["settings"] = {
                k: v for k, v in act["settings"].items() if k != "seed"
            }
            proof["hardware"] = {
                k: act[k] for k in ("devices", "version", "view", "lens", "shape")
            }
            proof["cycles"] = plan["cycles"]
            if not expected:
                expected = proof
            assert proof == expected and job["seed"] == act["settings"]["seed"]
            src = folder / (name + ".f32")
            cases.append((i, job["seed"], src, pm.digest(src)))
    assert len({s for _, s, _, _ in cases}) == len(cases) == 15
    inputs = []
    for n in (104, 105):
        d = root / f"round{n}"
        for r in read(d / "seed.csv"):
            path = d / r["scene"] / (r["mode"] + "_" + r["seed"]) / "linear.f32"
            assert pm.digest(path) == r["hash"]
            inputs.append((n, r, image(path, 1280, 720).astype(float)))
    for batch, s, path, digest in cases:
        y = image(path, 1280, 720).astype(float)
        for n, r, x in inputs:
            xsum, ysum, delta, signal = sums(x, y)
            e = gate.meanerr(x, y)
            q = gate.nrmse(x, y)
            if batch == n and s == int(r["seed"]):
                assert (
                    abs(float(r["bias_pct"]) - e) < 1e-6
                    and abs(float(r["raw_pct"]) - q) < 1e-6
                )
            records.append(
                {
                    "round": n,
                    "mode": r["mode"],
                    "seed": int(r["seed"]),
                    "reference_round": batch,
                    "reference_seed": s,
                    "nrmse_pct": q,
                    "energy_pct": e,
                    "qualified": q <= 6 and abs(e) <= 2,
                    "margin": q <= 5.6 and abs(e) <= 1.5,
                    "total": xsum,
                    "reference": ysum,
                    "squared_error": delta,
                    "reference_power": signal,
                    "source_sha": r["hash"],
                    "reference_sha": digest,
                }
            )
    assert len(records) == 270 and len(prices) == 9
    save(dst / "cross.csv", records)
    for n, mode in sorted({(v["round"], v["mode"]) for v in records}):
        group = [x for x in records if x["round"] == n and x["mode"] == mode]
        worst = max(group, key=lambda x: x["nrmse_pct"])
        print(
            n,
            mode,
            sum(x["qualified"] for x in group),
            sum(x["margin"] for x in group),
            round(worst["nrmse_pct"], 4),
            round(max(abs(x["energy_pct"]) for x in group), 4),
            worst["seed"],
            worst["reference_seed"],
        )


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
