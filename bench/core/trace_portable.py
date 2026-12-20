"""Replay paired still timing gates and glass diagnostics from exported evidence with plain Python 3.10+.

The report archives contain scalar image sums, not whole frames. Use --extract only
in the original raw data directory after the native audit. This extra check does
not replace the unmodified pair reducer or change which modes are eligible.
"""

import csv
import hashlib
import json
import math
import struct
import sys
from pathlib import Path
from statistics import median
from zipfile import ZipFile

SEEDS = {
    90: (1013, 2027, 4051),
    96: (1877, 7937, 16381),
    99: (1877, 7937, 16381),
    102: (1571, 5657, 13859),
    104: (7127, 11939, 29017),
    105: (3041, 18427, 44119),
    107: (3041, 18427, 44119),
    109: (1877, 7937, 16381),
    112: (3041, 18427, 44119),
    113: (13147, 33857, 52813),
    114: (13147, 33857, 52813),
    115: (3041, 18427, 44119),
    116: (16319, 37447, 57163),
    117: (13147, 33857, 52813),
    118: (3041, 18427, 44119),
    119: (16319, 37447, 57163),
    120: (1931, 25997, 48647),
    121: (16319, 37447, 57163),
    122: (1877, 7937, 16381),
    123: (13147, 33857, 52813),
    124: (3041, 18427, 44119),
    125: (16319, 37447, 57163),
    128: (1877, 7937, 16381),
    132: (1877, 7937, 16381),
    140: (1877, 7937, 16381),
    142: (16319, 37447, 57163),
    143: (3041, 18427, 44119),
    144: (13147, 33857, 52813),
    145: (16319, 37447, 57163),
    129: (13147, 33857, 52813),
    137: (13147, 33857, 52813),
    130: (3041, 18427, 44119),
    138: (3041, 18427, 44119),
    131: (16319, 37447, 57163),
    139: (16319, 37447, 57163),
    133: (16319, 37447, 57163),
    134: (3041, 18427, 44119),
    135: (13147, 33857, 52813),
}
MODES = {
    90: 7,
    99: 1,
    102: 2,
    104: 3,
    105: 3,
    107: 8,
    109: 1,
    112: 10,
    113: 3,
    114: 5,
    115: 4,
    116: 4,
    117: 4,
    118: 4,
    119: 4,
    120: 4,
    121: 4,
    122: 3,
    123: 2,
    124: 2,
    125: 2,
    128: 3,
    132: 3,
    140: 3,
    142: 2,
    143: 2,
    144: 2,
    145: 2,
    129: 2,
    137: 2,
    130: 2,
    138: 2,
    131: 2,
    139: 2,
    133: 2,
    134: 2,
    135: 2,
}

SHAPE = (720, 1280, 3)


def rows(d, name):
    with (d / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["scene"] + "/" + r["mode"]


def sums(x, y):
    return [float(v.sum()) for v in (x, y, (x - y) ** 2, y**2)]


def extract(d, n):
    import numpy as np

    assert n in MODES
    seeds = SEEDS[n]
    known = {(key(r), int(r["seed"])): r["hash"] for r in rows(d, "seed.csv")}
    info = {}
    for row in rows(d, "speed.csv"):
        scene = row["scene"]
        name = key(row)
        a, b, sm = [], [], {}
        for seed in seeds:
            suffix = "_" + str(seed)
            p = d / (name + suffix) / "linear.f32"
            q = d / "cycles" / (scene + suffix + ".f32")
            assert hashlib.sha256(p.read_bytes()).hexdigest() == known[name, seed]
            x, y = [
                np.fromfile(path, "<f4").reshape(SHAPE).astype(float) for path in (p, q)
            ]
            assert np.isfinite(x).all() and np.isfinite(y).all()
            sm[str(seed)] = {
                "cycles_sha256": hashlib.sha256(q.read_bytes()).hexdigest(),
                "sums": sums(x, y),
            }
            a.append(x)
            b.append(y)
        sm["pair"] = sums((a[0] + a[1]) / 2, (b[0] + b[1]) / 2)
        if n >= 99:
            sm["cross"] = {
                f"{i}/{j}": sums(x, y)
                for i, x in zip(seeds, a, strict=True)
                for j, y in zip(seeds, b, strict=True)
            }
        info[name] = sm
    (d / "moments.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


def close(a, b):
    assert math.isclose(float(a), float(b), abs_tol=1e-7, rel_tol=1e-10), (a, b)


def errors(v):
    total, ref, sq, power = v
    return 100 * (total / ref - 1), 100 * math.sqrt(sq / power)


def patches(d):
    def pixels(k):
        buf = f.read(k + ".f32")
        assert len(buf) == 4071 * 12
        return [x for rgb in struct.iter_unpack("<fff", buf) for x in rgb]

    with ZipFile(d / "patches.zip") as f:
        assert f.testzip() is None
        records = rows(d, "window.csv")
        assert len(records) == 6 and all(
            r["timing_eligible"] == "False" for r in records
        )
        assert len(f.namelist()) == 9 and all(
            f"cy_{s}.f32" in f.namelist() for s in SEEDS[96]
        )
        assert not any(
            (d / k).exists() for k in ("speed.csv", "profile.json", "lease.json")
        )
        with ZipFile(d / "evidence.zip") as z:
            assert z.testzip() is None and "lease.json" not in z.namelist()
            for k in (
                "window.csv",
                "discard.json",
                "recheck.csv",
                "counters.csv",
                "PLAN.md",
            ):
                assert z.read(k) == (d / k).read_bytes()
            incident = json.loads(z.read("discard.json"))
            assert (
                incident["timing_eligible"] is False
                and incident["status"] == "discarded"
            )
            base = "perfume_glass/" + incident["job"] + "/"
            assert base + "actual.json" not in z.namelist()
            assert b"kIOGPUCommandBufferCallbackErrorInnocentVictim" in z.read(
                base + "gpu.log"
            )
            for row in records:
                completed = (
                    "perfume_glass/" + row["mode"] + "_" + row["seed"] + "/actual.json"
                )
                v = json.loads(z.read(completed))
                assert (
                    v["linear_hash"] == row["hash"]
                    and not any(v["limits"])
                    and not v["drift"]
                )
        for row in records:
            suffix = "_" + row["seed"]
            x, y = pixels(row["mode"] + suffix), pixels("cy" + suffix)
            err = errors(
                (
                    sum(x),
                    sum(y),
                    sum((a - b) ** 2 for a, b in zip(x, y, strict=True)),
                    sum(a * a for a in y),
                )
            )
            close(err[0], row["energy_pct"])
            close(err[1], row["linear_pct"])
            count = sum(sum(x[i : i + 3]) / 3 < 1e-4 for i in range(0, len(x), 3))
            close(100 * count / 4071, row["near_black_pct"])


def verify_glass(d, n=99):
    """Read this specific NumPy archive without importing numpy or loading pickles."""

    def avg(name):
        data = f.read(name + ".npy")
        assert data[:8] == b"\x93NUMPY\x01\x00"
        header = data[10 : 10 + int.from_bytes(data[8:10], "little")]
        assert b"(69, 59, 3)" in header
        fmt = "<f" if b"'<f4'" in header else "<d"
        assert fmt == "<f" or b"'<f8'" in header
        body = data[10 + len(header) :]
        assert len(body) == 4071 * 3 * struct.calcsize(fmt)
        return math.fsum(v for (v,) in struct.iter_unpack(fmt, body)) / (4071 * 3)

    with ZipFile(d / "crops.npz") as f, ZipFile(d / "evidence.zip") as log:
        assert f.testzip() is None
        assert log.read("flux.csv") == (d / "flux.csv").read_bytes()
        target = {s: avg("cycles_" + str(s)) for s in (8311, 15493, 23887)}
        reference = sum(target.values()) / len(target)
        for s in SEEDS[n]:
            raw = avg(f"metal_{s}_raw")
            for row in rows(d, "flux.csv"):
                if int(row["seed"]) != s:
                    continue
                level = avg(f"stage_{s}_" + row["stage"])
                close(level, row["mean"])
                close(100 * (level / raw - 1), row["raw_pct"])
                close(100 * (level / reference - 1), row["target_pct"])
                for k, v in target.items():
                    close(100 * (level / v - 1), row[f"ref{k}"])
            out = avg(f"metal_{s}_f32")
            close(out, avg(f"stage_{s}_out"))
            if n == 99:
                assert abs(out / raw - 1) <= 0.02
            else:
                row = next(v for v in rows(d, "cross.csv") if int(v["seed"]) == s)
                close(100 * (out / raw - 1), row["post_raw_pct"])
                close(100 * (out / reference - 1), row["post_pct"])
                for k, v in target.items():
                    close(100 * (out / v - 1), row[f"vs_{k}"])
            print(
                s,
                "glass vs raw",
                round(100 * (out / raw - 1), 3),
                "% vs reference",
                round(100 * (out / reference - 1), 3),
                "%",
            )
        for row in rows(d, "commands.csv"):
            assert (
                float(row["max_ms"]) <= 12
                and int(row["largest" if n == 99 else "paths"]) <= 16384
            )
        assert log.read("commands.csv") == (d / "commands.csv").read_bytes()
        assert len(rows(d, "commands.csv")) == 12


def verify_extra_pairs(d, info, rec, evidence):
    """Recompute all 270 comparisons. Keep historical timings out of the price."""
    for f in ("cross.csv", "robust.csv"):
        assert (d / f).read_bytes() == evidence.read(f)
    pairs = rows(d, "cross.csv")
    summary = rows(d, "robust.csv")
    assert len(pairs) == 270 and len(summary) == 6
    refs = {}
    sources = {}
    seen = set()
    groups = {}
    for p in pairs:
        n, m, s = int(p["round"]), p["mode"], int(p["seed"])
        rid, t = int(p["reference_round"]), int(p["reference_seed"])
        assert n in (104, 105) and s in SEEDS[n]
        assert rid in (70, 90, 102, 104, 105) and (rid == 70 or t in SEEDS[rid])
        label = "phone_dark/" + m
        source = (n, m, s)
        v = [
            float(p[key])
            for key in ("total", "reference", "squared_error", "reference_power")
        ]
        ref = (rid, p["reference_sha"], v[1], v[3])
        assert refs.setdefault(t, ref) == ref
        trial = (p["source_sha"], v[0])
        assert sources.setdefault(source, trial) == trial
        assert (source, t) not in seen
        seen.add((source, t))
        if n == 105:
            assert rec[label, s]["hash"] == trial[0]
            close(v[0], info[label][str(s)]["sums"][0])
            if rid == 105:
                assert info[label][str(t)]["cycles_sha256"] == ref[1]
                assert v == info[label]["cross"][f"{s}/{t}"]
        e, q = errors(v)
        close(e, p["energy_pct"])
        close(q, p["nrmse_pct"])
        passed = abs(e) <= 2 and q <= 6
        extra = abs(e) <= 1.5 and q <= 5.6
        assert str(passed) == p["qualified"] and str(extra) == p["margin"]
        groups.setdefault((n, m), []).append((passed, extra, abs(e), q))
    assert len(refs) == 15 and len(sources) == 18 and len(groups) == 6
    assert len({ref[1] for ref in refs.values()}) == 15
    assert all(
        sum(r[0] == k for r in refs.values()) == 3 for k in (70, 90, 102, 104, 105)
    )
    for row in summary:
        n, m = int(row["round"]), row["mode"]
        g = groups.pop((n, m))
        assert len(g) == 45
        assert sum(p[0] for p in g) == int(row["qualified_of_45"])
        assert sum(p[1] for p in g) == int(row["margin_of_45"])
        close(max(p[2] for p in g), row["max_energy_pct"])
        close(max(p[3] for p in g), row["max_nrmse_pct"])
        if n == 105:
            ms = [
                json.loads(evidence.read(f"phone_dark/{m}_{s}/actual.json"))["ms"]
                for s in SEEDS[105]
            ]
            times = [t for batch in ms for t in batch]
            assert len(times) == 9
            assert sum(t <= 115 for t in times) == int(row["hot_115_of_9"])
            assert sum(median(ts) <= 115 for ts in ms) == int(row["seed_115_of_3"])
            close(min(times), row["hot_min_ms"])
            close(max(times), row["hot_max_ms"])
    print("270 cross-checks verified. Current hot-frame tails verified.")


def replay(d, n):
    if n == 96:
        patches(d)
        print("96 discarded. Six completed patch pairs checked. No timing.")
        return
    assert n in MODES
    seeds = SEEDS[n]
    if n in (99, 109, 122, 128, 132, 140):
        verify_glass(d, n)
    info = json.loads((d / "moments.json").read_bytes())
    rec = {(key(r), int(r["seed"])): r for r in rows(d, "seed.csv")}
    table = rows(d, "speed.csv")
    assert len(info) == len(table) == MODES[n] and len(rec) == 3 * len(table)
    with ZipFile(d / "evidence.zip") as f:
        assert not f.testzip()
        for name in [
            "seed.csv",
            "speed.csv",
            "verified.csv" if n == 90 else "hot.csv" if n >= 107 else "pacing.csv",
            "PLAN.md",
            "counters.csv",
        ]:
            assert f.read(name) == (d / name).read_bytes()
        assert 0 < json.loads(f.read("lease.json"))["seconds"] < 600
        if n == 105:
            verify_extra_pairs(d, info, rec, f)
        cy = json.loads(f.read("cycles/actual.json"))
        batch = json.loads(f.read("batch.json"))
        assert len(batch["jobs"]) == len(rec)
        for row in table:
            label = key(row)
            accum = info[label]
            e, r = errors(accum["pair"])
            close(e, row["bias_pct"])
            close(r, row["spatial_pct"])
            assert float(row["clip_pp"]) == 0
            ok = abs(e) <= 2 and r <= 6
            left, right = [], []
            samples = []
            for s in seeds:
                single = rec[label, s]
                e, r = errors(accum[str(s)]["sums"])
                close(e, single["bias_pct"])
                close(r, single["raw_pct"])
                ok &= abs(e) <= 2 and r <= 6
                prefix = label + "_" + str(s) + "/"
                a = json.loads(f.read(prefix + "actual.json"))
                plan = json.loads(f.read(prefix + "plan.json"))
                assert (
                    plan["sha256"]
                    == (batch["before"] if row["mode"] == "refPrior" else batch)["sha"]
                    and a["linear_hash"] == single["hash"]
                )
                assert a["device"] == "metal" and a["seed"] == s and a["attempts"] == 4
                assert (
                    a["limits"] == [0, 0, 0] and a["drift"] == 0 and len(a["ms"]) == 3
                )
                assert single["same_schedule"] == "True" and a["spp"] == int(row["spp"])
                assert (
                    f.read(prefix + "gpu.log").count(
                        b"unclamped=true filter_glossy=false"
                    )
                    == 4
                )
                assert int(plan["flags"]["NB_PHYSICS_REFERENCE"]) == (
                    row["glossy"] == "12"
                )
                b = cy[row["scene"] + "_" + str(s)]
                t = b["settings"]
                assert (
                    t["seed"] == s and t["samples"] == 128 and t["glossy_bounces"] == 12
                )
                assert (
                    t["blur_glossy"]
                    == t["sample_clamp_direct"]
                    == t["sample_clamp_indirect"]
                    == 0
                )
                assert (
                    t["denoising_quality"] == "HIGH"
                    and t["denoising_prefilter"] == "ACCURATE"
                )
                assert (
                    t["use_adaptive_sampling"]
                    and t["use_denoising"]
                    and t["denoising_use_gpu"]
                )
                close(t["adaptive_threshold"], 0.05)
                times = [g - w for g, w in zip(b["gross"], b["write"], strict=True)]
                assert len(times) == 4
                for ms, reported in zip(times[1:], b["ms"], strict=True):
                    close(ms, reported)
                if n >= 107:
                    runs = [
                        v
                        for v in rows(d, "hot.csv")
                        if v["mode"] == row["mode"] and int(v["seed"]) == s
                    ]
                    for i, (v, ms) in enumerate(zip(runs, a["ms"], strict=True)):
                        close(v["ms"], ms)
                        close(v["trace"], a["trace"][i])
                        close(v["den"], a["den"][i])
                        assert (
                            int(v["run"]) == i + 1
                            and str(ms <= 100.7) == v["in_budget"]
                        )
                        samples.append(ms)
                left.append(median(a["ms"]))
                right.append(median(times[1:]))
                close(left[-1], single["ms"])
                close(right[-1], single["cy_ms"])
            close(median(left), row["ms"])
            close(median(right), row["cy_ms"])
            pinned = {
                137: 129,
                138: 130,
                139: 131,
                140: 128,
                142: 131,
                143: 130,
                144: 129,
                145: 131,
            }.get(n)
            if pinned:
                src = json.loads(f.read("batch.json"))["cycles_baseline"]
                assert (
                    src["same_lease"] is False
                    and src["round"] == int(row["cycles_source"]) == pinned
                )
                assert 0 < src["lease"]["seconds"] < 270
                for filename, sha in src["sha256"].items():
                    if filename.endswith(".f32"):
                        seed = filename.removesuffix(".f32").rsplit("_", 1)[1]
                        assert accum[seed]["cycles_sha256"] == sha
                    else:
                        assert (
                            hashlib.sha256(f.read("cycles/" + filename)).hexdigest()
                            == sha
                        )
                assert not row["speed"]
            ratio_key = "historical_ratio" if pinned else "speed"
            assert str(ok) == row["qualified"] and bool(row[ratio_key]) == ok
            if n >= 99:
                within = 0
                for i in seeds:
                    for j in seeds:
                        v = accum["cross"][f"{i}/{j}"]
                        close(v[0], accum[str(i)]["sums"][0])
                        close(v[1], accum[str(j)]["sums"][1])
                        if i == j:
                            assert v == accum[str(i)]["sums"]
                        e, r = errors(v)
                        within += int(abs(e) <= 2 and r <= 6)
                print(label, "cross", within, "/9")
            if n >= 107:
                summary = next(
                    v for v in rows(d, "robust.csv") if v["mode"] == row["mode"]
                )
                assert len(samples) == 9
                close(summary["max"], max(samples))
                close(summary["min"], min(samples))
                threshold = (
                    median(right) / 10
                    if n >= 122 and row["scene"] == "perfume_glass"
                    else 100.7
                )
                assert int(summary["pass_count"]) == sum(
                    v <= threshold for v in samples
                )
                assert int(summary["cross"]) == within
                print(label, "budget", summary["pass_count"], "/9, max", max(samples))
            if ok:
                close(median(right) / median(left), row[ratio_key])
            print(
                n,
                label,
                round(median(right), 2),
                round(median(left), 2),
                ("historical only " if pinned else "") + f"{float(row[ratio_key]):.2f}x"
                if ok
                else "failed",
            )


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1:] == ["--extract"]:
        raise SystemExit("usage: trace_portable.py [--extract] roundNN [roundNN ...]")
    if not __debug__:
        raise RuntimeError("Run without -O")
    for folder in sys.argv[1:]:
        if folder == "--extract":
            continue
        dest = Path(folder)
        number = int(dest.name.removeprefix("round"))
        if "--extract" in sys.argv:
            extract(dest, number)
        else:
            replay(dest, number)
