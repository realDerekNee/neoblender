"""Replay the R90 price gates and R96 image diagnostics from exported evidence with plain Python 3.10+.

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

SEEDS = {90: (1013, 2027, 4051), 96: (1877, 7937, 16381)}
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

    assert n == 90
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


def replay(d, n):
    if n == 96:
        patches(d)
        print("96 discarded. Six completed patch pairs checked. No timing.")
        return
    assert n == 90
    seeds = SEEDS[n]
    info = json.loads((d / "moments.json").read_bytes())
    rec = {(key(r), int(r["seed"])): r for r in rows(d, "seed.csv")}
    table = rows(d, "speed.csv")
    assert len(info) == len(table) == 7 and len(rec) == 3 * len(table)
    with ZipFile(d / "evidence.zip") as f:
        assert not f.testzip()
        for name in [
            "seed.csv",
            "speed.csv",
            "verified.csv",
            "PLAN.md",
            "counters.csv",
        ]:
            assert f.read(name) == (d / name).read_bytes()
        assert 0 < json.loads(f.read("lease.json"))["seconds"] < 600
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
                    plan["sha256"] == batch["sha"]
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
                left.append(median(a["ms"]))
                right.append(median(times[1:]))
                close(left[-1], single["ms"])
                close(right[-1], single["cy_ms"])
            close(median(left), row["ms"])
            close(median(right), row["cy_ms"])
            assert str(ok) == row["qualified"] and bool(row["speed"]) == ok
            if ok:
                close(median(right) / median(left), row["speed"])
            print(
                n,
                label,
                round(median(right), 2),
                round(median(left), 2),
                f"{float(row['speed']):.2f}x" if ok else "failed",
            )


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1:] == ["--extract"]:
        raise SystemExit("usage: trace_portable.py [--extract] round90 [round96]")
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
