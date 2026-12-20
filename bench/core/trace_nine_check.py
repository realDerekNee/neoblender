"""Recompute the 27-frame claim and all image-pair costs from saved moments and receipts."""

import json
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from trace_portable import SEEDS, close, errors, replay, rows

PANELS = (114, 115, 116)
REFERENCES = (70, 90, 102, 104, 112, 113, 116)
PROFILE = "ref80e085"
EXPERIMENTS = (PROFILE, "ref64e080", "ref96e085")
PHONE = "phone_dark"


def check(root):
    store = root / "round116"
    metrics = rows(store, "nine.csv")
    details = {(r["mode"], int(r["seed"])): r for r in metrics}
    assert len(details) == len(metrics) == 27
    signatures = {}
    fingerprints = {}
    sources = {}
    anchors = {}
    ref_set = {}
    group = {}
    leases = set()
    times = {m: [] for m in EXPERIMENTS}
    for n in PANELS:
        d = root / f"round{n}"
        replay(d, n)
        moments = json.loads((d / "moments.json").read_bytes())
        receipts = rows(d, "seed.csv")
        with ZipFile(d / "evidence.zip") as z:
            leases.add(z.read("lease.json"))
            job = json.loads(z.read("batch.json"))
            assert job["primary"] == PROFILE and job["snapshot"] == "7a2761071fde"
            for mode in EXPERIMENTS:
                label = PHONE + "/" + mode
                for seed in SEEDS[n]:
                    k = mode, seed
                    assert k not in sources
                    data = details[k]
                    (tasks,) = [j for j in job["jobs"] if j["mode"] == f"{mode}_{seed}"]
                    assert tasks["settings"]["NB_CORE_ISLANDS"] == "1"
                    inp = json.loads(z.read(f"{label}_{seed}/plan.json"))["input"]
                    sig = (
                        job["sha"],
                        tasks["settings"],
                        tasks["scene"],
                        tasks["w"],
                        tasks["spp"],
                        inp,
                    )
                    assert (
                        signatures.setdefault(mode, sig) == sig
                        and int(data["round"]) == n
                    )
                    (r,) = [r for r in receipts if (r["mode"], int(r["seed"])) == k]
                    sources[k] = r["hash"], moments[label][str(seed)]["sums"][0], n
                    a = [
                        float(v["ms"])
                        for v in rows(d, "hot.csv")
                        if (v["mode"], int(v["seed"])) == k
                    ]
                    assert len(a) == 3 and int(data["hits"]) == sum(
                        x <= 100.7 for x in a
                    )
                    for key, val in [
                        ("ms", median(a)),
                        ("max_ms", max(a)),
                        ("cy_ms", r["cy_ms"]),
                        ("energy", r["bias_pct"]),
                        ("linear", r["raw_pct"]),
                        ("width", r["width"]),
                    ]:
                        close(data[key], val)
                    (verdict,) = [
                        row["qualified"]
                        for row in rows(d, "speed.csv")
                        if row["mode"] == mode
                    ]
                    if verdict == "True":
                        close(data["ratio"], float(r["cy_ms"]) / median(a))
                        close(data["slow_ratio"], float(r["cy_ms"]) / max(a))
                    else:
                        assert not data["ratio"] and not data["slow_ratio"]
                    if n == 116:
                        fingerprints[seed] = moments[label][str(seed)]["cycles_sha256"]
                    times[mode].extend(a)
    assert len(leases) == 1
    spec = None
    for n in REFERENCES:
        path = root / f"round{n}" / "cycles"
        p = json.loads((path / "plan.json").read_bytes())
        runs = json.loads((path / "actual.json").read_bytes())
        for name, v in p["cases"].items():
            if not name.startswith(PHONE + "_"):
                continue
            seed = v["seed"]
            assert seed not in ref_set
            ref_set[seed] = n
            run = runs[name]
            assert run["settings"] == {**p["cycles"], "seed": seed, "samples": 128}
            sig = (
                {k: r for k, r in v.items() if k != "seed"},
                p["cycles"],
                [run[k] for k in ("version", "view", "lens", "shape", "devices")],
            )
            if spec is None:
                spec = sig
            assert sig == spec
    assert len(ref_set) == 21
    seen = set()
    for r in rows(store, "pairs.csv"):
        key = r["mode"], int(r["seed"])
        m = key[0]
        ref = int(r["ref_seed"])
        assert (key, ref) not in seen and ref_set[ref] == int(r["ref_round"])
        seen.add((key, ref))
        sha, total, n = sources[key]
        vals = [float(r[k]) for k in ("total", "target", "squared_error", "power")]
        close(vals[0], total)
        assert r["hash"] == sha and int(r["round"]) == n
        sig = r["reference_hash"], vals[1], vals[3]
        assert anchors.setdefault(ref, sig) == sig
        if ref in fingerprints:
            assert fingerprints[ref] == sig[0]
        e, q = errors(vals)
        close(r["energy"], e)
        close(r["linear"], q)
        ok = abs(e) <= 2 and q <= 6
        assert str(ok) == r["ok"]
        group.setdefault(m, []).append((ok, abs(e), q))
    assert len(seen) == 567 and len({r[0] for r in anchors.values()}) == 21
    for m in EXPERIMENTS:
        valid, e, q = zip(*group[m], strict=True)
        print(
            m,
            sum(t <= 100.7 for t in times[m]),
            "/27, slowest",
            round(max(times[m]), 4),
            "ms",
            sum(valid),
            "/189, worst energy/linear",
            round(max(e), 5),
            round(max(q), 5),
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    check(Path(sys.argv[1]) if sys.argv[1:] else Path(__file__).parent)
