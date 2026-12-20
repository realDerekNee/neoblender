"""Verify rounds 66-73 from the committed CSVs and archives. No renderer required."""

import csv
import itertools
import json
import re
import sys
import zipfile
from pathlib import Path
from statistics import median

LIMITS = ("traversal", "shadow", "bounce")
LIMIT_LOG = r"nb: ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)"
PRODUCTS = ("phone_dark", "perfume_glass")
FRAMES = {66: 63, 67: 340, 68: 72, 69: 32, 70: 72, 71: 108, 72: 120, 73: 32}


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def check_turn(d, z, prev_ns):
    times = []
    keys = sorted(k for k in z.namelist() if k.endswith("lease.json"))
    if d.name == "round73":
        assert not keys
        keys = ["discard.json"]
    for key in keys:
        t = json.loads(z.read(key))
        since = t["end_ns"] * 1e-9 - t["seconds"]
        assert since >= prev_ns * 1e-9 + 29.95 and 0 < t["seconds"] < 600, (d, key)
        prev_ns = t["end_ns"]
        times.append(t["seconds"])
    assert len(times) == (2 if d.name == "round68" else 1)
    return times, prev_ns


def parse(p, r, log):
    assert len(r["ms"]) == 3 and r["warm_ms"] == median(r["ms"])
    assert r["trace_ms"] == median(r["trace"])
    assert r["denoise_ms"] == median(r["den"])
    times = re.findall(r"gpu kernel\s+([\d.]+) ms \((\d+) command buffers", log)
    guides = re.findall(r"gpu guide\s+([\d.]+) ms", log)
    assert len(guides) in (0, 4)
    gaps = re.findall(r"trace idle gaps=(\d+)", log)
    assert len(times) == len(gaps) == 4, p
    # Take the middle wall-clock render, keeping all of its components
    # together. The pauses are *requested* durations, not measured sleeps.
    index = r["ms"].index(r["warm_ms"])
    gpu, n = times[index + 1]
    pause = 3 * int(gaps[index + 1])
    trace = r["trace"][index]
    den = r["den"][index]
    return {
        "scene": r["scene"],
        "mode": r["mode"].rsplit("_", 1)[0],
        "seed": r["seed"],
        "run": index + 1,
        "spp": r["spp"],
        "commands": int(n),
        "ms": r["warm_ms"],
        "trace_ms": trace,
        "gpu_ms": float(gpu),
        "guide_in_gpu_ms": float(guides[index + 1]) if guides else 0,
        "requested_ms": pause,
        "other_trace_ms": trace - float(gpu) - pause,
        "den_ms": den,
        "outside_ms": r["warm_ms"] - trace - den,
        "drift": r["drift"],
    }


def compare(d, by_seed, pairs):
    # Recompute eligibility from stored scores instead of trusting the summary.
    cy = {
        r["scene"]: r
        for r in read(d.parent / "round66/history.csv")
        if r["engine"] == "cycles"
    }
    rows = read(d / "speed.csv")
    assert set(by_seed) == {(r["scene"], r["mode"]) for r in rows}
    if d.name in ("round68", "round70", "round72"):
        cdir = d.parent / "round70" if d.name == "round72" else d
        with zipfile.ZipFile(cdir / "evidence.zip") as z:
            matched = json.loads(z.read("cycles/actual.json"))
            spec = json.loads(z.read("cycles/plan.json"))
        for key, actual in matched.items():
            plan = spec["cases"][key]
            assert actual["settings"] == {
                **spec["cycles"],
                "seed": plan["seed"],
                "samples": 128,
            }
            assert actual["devices"] and len(actual["ms"]) == 3
    for r in rows:
        sc, mode = r["scene"], r["mode"]
        group = by_seed[sc, mode]
        assert len(group) == 3
        for k, col in (
            ("warm_ms", "ms"),
            ("trace_ms", "trace_ms"),
            ("denoise_ms", "denoise_ms" if "denoise_ms" in r else "den_ms"),
        ):
            assert median(v[k] for v in group.values()) == float(r[col]), (sc, mode)
        if d.name == "round71":
            # A pass at a single seed, or an unstable repeat, cannot qualify.
            score = [
                x for x in read(d / "seed.csv") if (x["scene"], x["mode"]) == (sc, mode)
            ]
            assert {int(x["seed"]) for x in score} == set(group) and len(score) == len(
                group
            )
            assert float(cy[sc]["ms"]) == float(r["cy_ms"])
            passed_count = 0
            for x in score:
                gt = all(
                    float(x[k]) >= float(cy[sc][k]) for k in ("psnr", "ssim", "edge_db")
                )
                gt &= int(x["outliers"]) <= int(cy[sc]["outliers"])
                assert gt == (x["gate4"] == "True")
                assert int(x["drift"]) == group[int(x["seed"])]["drift"]
                passed_count += int(gt and not int(x["drift"]))
            assert passed_count == int(r["accepted"])
            margins = ("psnr", "ssim", "edge_db", "outliers_margin")
            passed = all(float(r[k]) >= 0 for k in margins) and not int(r["max_drift"])
            assert passed == (int(r["accepted"]) == len(group))
            assert all(
                (x["valid"] == "True")
                == (x["gate4"] == "True" and int(x["drift"]) == 0)
                for x in score
            )
        else:
            cy_ms = median(median(matched[f"{sc}_{seed}"]["ms"]) for seed in group)
            assert cy_ms == float(r["cycles_ms"])
            if d.name != "round72":
                assert r["speedup"] == ""
                assert r["qualified"] == "False"
                assert (
                    abs(float(r["bias_pct"])) > 2
                    or float(r["spatial_pct"]) > 6
                    or abs(float(r["third_bias_pct"])) > 2
                    or float(r["third_pct"]) > 6
                    or r["clean"] != "True"
                )
                continue
            ok = (
                abs(float(r["mean_pct"])) <= 2
                and float(r["spatial_pct"]) <= 6
                and abs(float(r["holdout_bias_pct"])) <= 2
                and float(r["holdout_pct"]) <= 6
                and r["clean"] == "True"
            )
            assert ok == (r["qualified"] == "True")
    for sc in PRODUCTS:
        if d.name in ("round68", "round70"):
            chain = ["old", "base", "fast"]
        elif d.name == "round71":
            chain = (["native"] if sc == PRODUCTS[0] else []) + [
                "old",
                "base",
                "fast",
                "packed",
            ]
        elif d.name == "round72":
            chain = ["dense", "compact", "shade", "sort", "focus"]
        else:
            raise AssertionError(d)
        for a, b in itertools.pairwise(chain):
            x, y = by_seed[sc, a], by_seed[sc, b]
            assert x.keys() == y.keys()
            assert all(x[s]["spp"] == y[s]["spp"] for s in x)
            for key in ("trace_ms", "denoise_ms", "warm_ms"):
                delta = [x[s][key] - y[s][key] for s in x]
                pairs.append(
                    {
                        "round": d.name,
                        "scene": sc,
                        "before": a,
                        "after": b,
                        "cost": key,
                        "seeds": len(delta),
                        "wins": sum(t > 0 for t in delta),
                        "minimum_saved_ms": min(delta),
                        "median_saved_ms": median(delta),
                        "maximum_saved_ms": max(delta),
                        "drift_groups": sum(
                            bool(x[s]["drift"] or y[s]["drift"]) for s in x
                        ),
                    }
                )


def check_discard(d, z):
    # There is no counter record for a failed command. Do not infer zeros.
    rec = json.loads(z.read("discard.json"))
    assert rec["exit"] == 76 and rec["failed_limits"] is None and rec["speedup"] is None
    assert rec["status"] == "discarded"
    take, free, turn = z.read("queue.log").decode().splitlines()
    start, end, epoch, pid = map(int, turn.split())
    assert (end - start) / 1e9 == rec["seconds"] and epoch == rec["end_ns"]
    assert pid == rec["holder"] and "take " in take and "free " in free
    assert all(f"pid {pid} " in line and "run round73" in line for line in (take, free))
    p = rec["failed_case"]
    assert p == "perfume_glass/base_233" and p + "/actual.json" not in z.namelist()
    log = z.read(p + "/gpu.log").decode()
    assert not re.findall(LIMIT_LOG, log)
    assert (
        "kIOGPUCommandBufferCallbackErrorHang" in log and "before CPU fallback" in log
    )
    assert "commands n=192 " in log and "trace command 193 failed" in log
    assert "preset=false fixed=false sort_hits=false" in log
    # The successful configuration at seed 42 is a control, not a retry.
    ctl = z.read("perfume_glass/base_42/gpu.log").decode()
    assert ctl.count("gpu guide") == 4 and ctl.count("193 command buffers") == 4
    rows = read(d / "speed.csv")
    assert [x["status"] for x in rows] == ["discarded"] * 8 + ["failed_warmup"] + [
        "not_run"
    ] * 23
    assert all(
        x["qualified"] == "False" and x["ms"] == x["speedup"] == "" for x in rows
    )
    scores = read(d / "seed.csv")
    assert len(scores) == 8 and all(
        x["seed"] == "42" and x["qualified"] == "False" for x in scores
    )
    return p + "/gpu.log"


def audit(root, last):
    if not __debug__:
        raise RuntimeError("requires assertions enabled")
    receipts, budgets, pairs, speaker = [], [], [], []
    prev = 0
    inputs = {}
    for n in range(66, last + 1):
        d = root / f"round{n}"
        by_seed = {}
        rows = read(d / "counters.csv")
        normal = 0
        controls = 0
        drift = 0
        counts = [0, 0, 0]
        with zipfile.ZipFile(d / "evidence.zip") as z:
            assert not z.testzip()
            turns, prev = check_turn(d, z, prev)
            paths = {f"{x['scene']}/{x['run']}/gpu.log" for x in rows}
            assert len(rows) == len(paths)
            if n == 73:
                paths.add(check_discard(d, z))
            assert paths == {k for k in z.namelist() if k.endswith("gpu.log")}
            for row in rows:
                sc, mode = row["scene"], row["run"]
                p = f"{sc}/{mode}"
                record = json.loads(z.read(p + "/actual.json"))
                plan = json.loads(z.read(p + "/plan.json"))
                log = z.read(p + "/gpu.log").decode()
                flags = plan["flags"]
                assert flags["NB_CORE_PACED"] == flags["BENCH_REQUIRE_GPU"] == "1"
                assert plan["input"] == inputs.setdefault(sc, plan["input"])
                assert record["device"] == "metal" and "Metal retry" not in log
                assert log.count("backoff=true") == record["attempts"]
                (response,) = [
                    json.loads(line)
                    for line in log.splitlines()
                    if line.startswith("{")
                ]
                assert all(
                    record[key] == v for key, v in response.items() if key != "mode"
                )
                if n >= 68:
                    assert record["w"] == 1280 and record["h"] == 720
                    assert flags["NB_PHYSICS_REFERENCE"] == (
                        "0" if n in (69, 71, 73) else "1"
                    )
                    wf = not mode.startswith("native_")
                    assert (flags["NB_WAVEFRONT"] == "1") == wf
                    assert log.count("hb: metal wf") == (
                        record["attempts"] if wf else 0
                    )
                    assert record["denoiser"] == "oidn-quality-metal"
                    assert "NB_PROFILE_PASSES" not in flags
                assert record["scene"] == sc and record["mode"] == mode
                assert int(row["drift"]) == record["drift"]
                assert int(row["spp"]) == record["spp"]
                readbacks = re.findall(LIMIT_LOG, log)
                assert len(readbacks) == record["attempts"] == int(row["n"])
                nums = [sum(map(int, entries)) for entries in zip(*readbacks)]
                assert nums == record["limits"] == [int(row[k]) for k in LIMITS]
                if mode.startswith("positive"):
                    assert sc == "alpha-contact" and flags["BENCH_TINY_LIMITS"] == "1"
                    assert sum(nums) > 0 and n == 66
                    controls += len(readbacks)
                    continue
                assert "BENCH_TINY_LIMITS" not in flags
                counts = [a + b for a, b in zip(counts, nums)]
                normal += len(readbacks)
                drift += int(bool(record["drift"]))
                if sc == "speaker_light":
                    speaker.append(
                        (n, record["w"], record["h"], record["spp"], len(readbacks))
                    )
                if n in (68, 70, 71, 72):
                    assert sc in PRODUCTS
                    item = parse(p, record, log)
                    budgets.append({"round": n, **item})
                    by_seed.setdefault((sc, item["mode"]), {})[record["seed"]] = record
        assert normal == FRAMES[n] and controls == (2 if n == 66 else 0)
        assert counts == [0, 0, 0]
        if n in (68, 70, 71, 72):
            compare(d, by_seed, pairs)
        receipts.append(
            {
                "round": n,
                "turns": len(turns),
                "total_s": sum(turns),
                "longest_s": max(turns),
                "normal": normal,
                "unread": int(n == 73),
                "discarded_batch": n == 73,
                "controls": controls,
                "drift_groups": drift,
                **dict(zip(LIMITS, counts)),
            }
        )
    assert speaker == [(66, 256, 144, 4, 1)]
    return receipts, budgets, pairs


if __name__ == "__main__":
    root = Path(sys.argv[1])
    records, costs, paired = audit(root, 73)
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    for data, name in ((records, "turns"), (costs, "frame_budget"), (paired, "pairs")):
        rows = Path(sys.argv[2]) / (name + ".csv")
        if rows.exists():
            raise FileExistsError(f"use an empty output folder: {rows}")
        write(rows, data)
    print(
        sum(t["normal"] for t in records), "counter readbacks verified at normal limits"
    )
