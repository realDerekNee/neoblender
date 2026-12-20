"""Independent replay of the frozen choice, both batches and all reference pairings."""

import json
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from trace_portable import SEEDS, close, errors, replay, rows

BATCHES = (112, 113)
SCENE = "phone_dark"


def select(d):
    table = {r["mode"]: r for r in rows(d, "robust.csv")}
    eligible = []
    for row in rows(d, "speed.csv"):
        name = row["mode"]
        if (
            name == "refGuard"
            or row["qualified"] != "True"
            or table[name]["cross"] != "9"
        ):
            continue
        worst = float(table[name]["max"])
        eligible.append(
            {
                "mode": name,
                "met": worst <= 100.7 and float(row["speed"]) >= 10,
                "margin": float(row["worst_pct"]) <= 5.6
                and float(row["worst_bias_pct"]) <= 1.5,
                "max": worst,
                "ms": float(row["ms"]),
            }
        )
    return sorted(
        eligible,
        key=lambda r: (not r["met"], not r["margin"], r["max"], r["ms"], r["mode"]),
    )


def verify(root):
    dest = root / "round113"
    ranking = select(root / "round112")
    assert ranking == json.loads((dest / "selection.json").read_bytes())
    mode = ranking[0]["mode"]
    label = f"{SCENE}/{mode}"
    sig = None
    accepted = {}
    cycles = {}
    summary = {(int(r["round"]), int(r["seed"])): r for r in rows(dest, "six.csv")}
    times = []
    for n in BATCHES:
        d = root / f"round{n}"
        replay(d, n)
        m = json.loads((d / "moments.json").read_bytes())[label]
        with ZipFile(d / "evidence.zip") as z:
            batch = json.loads(z.read("batch.json"))
            assert batch["primary"] == mode
            runs = json.loads(z.read("cycles/actual.json"))
            for seed in SEEDS[n]:
                key = (n, seed)
                name = f"{mode}_{seed}"
                (job,) = [j for j in batch["jobs"] if j["mode"] == name]
                shot = json.loads(z.read(f"{SCENE}/{name}/plan.json"))
                signature = (
                    batch["sha"],
                    job["scene"],
                    job["settings"],
                    job["w"],
                    job["spp"],
                    shot["input"],
                )
                if sig is None:
                    sig = signature
                assert sig == signature
                (single,) = [
                    r
                    for r in rows(d, "seed.csv")
                    if r["mode"] == mode and int(r["seed"]) == seed
                ]
                h = summary[key]
                assert h["mode"] == mode

                def series(name, s=seed, folder=d):
                    data = [
                        float(r["ms"])
                        for r in rows(folder, "hot.csv")
                        if r["mode"] == name and int(r["seed"]) == s
                    ]
                    assert len(data) == 3
                    return data

                t = series(mode)
                times.extend(t)
                old = median(series("refGuard"))
                cy = median(runs[f"{SCENE}_{seed}"]["ms"])
                assert int(h["pass"]) == sum(x <= 100.7 for x in t)
                for col, v in [
                    ("cycles", cy),
                    ("guard", old),
                    ("neo", median(t)),
                    ("max", max(t)),
                    ("versus_guard", old / median(t)),
                    ("nrmse", single["raw_pct"]),
                    ("energy", single["bias_pct"]),
                ]:
                    close(h[col], v)
                (verdict,) = [
                    r["qualified"] for r in rows(d, "speed.csv") if r["mode"] == mode
                ]
                if verdict == "True":
                    close(h["ratio"], cy / median(t))
                    close(h["ratio_worst"], cy / max(t))
                else:
                    assert not h["ratio"] and not h["ratio_worst"]
                accepted[key] = (single["hash"], m[str(seed)]["sums"], m["cross"])
                cycles[key] = m[str(seed)]["cycles_sha256"]
    assert set(accepted) == set(summary) and len(summary) == 6
    specs = {}
    config = None
    for n in (70, 90, 102, 104, *BATCHES):
        sub = root / f"round{n}" / "cycles"
        plan = json.loads((sub / "plan.json").read_bytes())
        actual = json.loads((sub / "actual.json").read_bytes())
        for k, case in plan["cases"].items():
            if not k.startswith(SCENE + "_"):
                continue
            job = actual[k]
            seed = case["seed"]
            assert job["settings"] == {**plan["cycles"], "seed": seed, "samples": 128}
            meta = (
                {k: v for k, v in case.items() if k != "seed"},
                plan["cycles"],
                *[job[a] for a in ("version", "devices", "shape", "view", "lens")],
            )
            if config is None:
                config = meta
            assert meta == config and seed not in specs
            specs[seed] = n
    assert len(specs) == 18
    seen = set()
    refs = {}
    passed = margin = 0
    mx_e = mx_r = 0
    for row in rows(dest, "historic.csv"):
        key = int(row["round"]), int(row["seed"])
        ref = int(row["ref_round"]), int(row["ref_seed"])
        assert (
            row["mode"] == mode and specs[ref[1]] == ref[0] and (key, ref) not in seen
        )
        seen.add((key, ref))
        sha, expected, cross = accepted[key]
        assert row["hash"] == sha
        data = [
            float(row[k])
            for k in ("total", "target", "squared_error", "reference_power")
        ]
        close(data[0], expected[0])
        info = (row["reference_hash"], data[1], data[3])
        assert info == refs.setdefault(ref, info)
        if ref in cycles:
            assert info[0] == cycles[ref]
        if key[0] == ref[0]:
            assert data == cross[f"{key[1]}/{ref[1]}"]
        e, r = errors(data)
        close(e, row["energy"])
        close(r, row["nrmse"])
        ok = abs(e) <= 2 and r <= 6
        reserve = abs(e) <= 1.5 and r <= 5.6
        assert row["ok"] == str(ok) and row["margin"] == str(reserve)
        passed += ok
        margin += reserve
        mx_e = max(mx_e, abs(e))
        mx_r = max(mx_r, r)
    assert (
        len(seen) == 108
        and len(refs) == 18
        and len({x[0] for x in refs.values()}) == 18
    )
    print(
        "selection",
        mode,
        "frames",
        sum(t <= 100.7 for t in times),
        "/18, worst",
        max(times),
    )
    print("all pairings", passed, "/108, reserve", margin, "/108, worst", mx_e, mx_r)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify(Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).parent)
