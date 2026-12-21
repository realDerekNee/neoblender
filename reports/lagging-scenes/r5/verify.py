"""Check the compact R5 evidence bundle without a renderer, GPU or external packages."""

import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def flag(value):
    if value not in ("True", "False"):
        raise ValueError(value)
    return value == "True"


def detail(row):
    # Keep exact integers at the limit. Flat crops carry no slope evidence.
    n, c, d = (int(row[k]) for k in ("neo_dot", "cycles_dot", "reference_dot"))
    err, other = (int(row[k]) for k in ("neo_sse", "cycles_sse"))
    assert min(err, other, d) >= 0
    sharp = (50 * (n - c) >= -d or 10 * n >= 9 * d) if d else err == 0
    assert (sharp and err <= other) == flag(row["passed"])
    assert flag(row["rmse_pass"]) == (err <= other)
    assert flag(row["flat_exact"]) == (d == 0 and err == 0)
    if d:
        assert flag(row["sharpness_pass"]) == sharp
    return sharp, err <= other, sharp and err <= other


def check_archived():
    counts = Counter()
    passed = Counter()
    seen = set()
    for r in records("before-boxes"):
        key = tuple(r[k] for k in ("commit", "scene", "seed", "crop"))
        assert key not in seen
        seen.add(key)
        counts[key[:2]] += 1
        passed[key[:2]] += detail(r)[2]
    scenes = records("before-scenes")
    assert len(set((r["commit"], r["scene"]) for r in scenes)) == len(scenes) == 18
    for r in scenes:
        key = r["commit"], r["scene"]
        assert int(r["available"]) == counts[key] and int(r["both"]) == passed[key]
        if not counts[key]:
            assert r["passed"] == ""
    print("Original measured frames, passing crops / available crops")
    for key in sorted(counts):
        print(*key, passed[key], "/", counts[key])


def identity(r):
    return r["scene"], r["seed"], r["tag"]


def check_native():
    timed = records("native-23T")
    frames = {identity(r): r for r in timed}
    witnesses = records("r23-replay")
    assert len(frames) == len(timed) == len(witnesses) == 18
    assert {identity(r) for r in witnesses} == set(frames)
    seen = set()
    gates = defaultdict(list)
    for r in records("native-23T-crops"):
        key = identity(r)
        assert (key, r["index"]) not in seen
        assert frames[key]["ticket"] == r["ticket"]
        seen.add((key, r["index"]))
        gates[key].append(detail(r))
    assert len(seen) == 168
    replay = Counter()
    for r in witnesses:
        key = identity(r)
        assert flag(r["required"]) and flag(r["same_camera"])
        assert frames[key]["linear_sha"] == r["linear"]
        ok = r["linear"] == r["source_linear"] and r["native_png"] == r["source_png"]
        assert flag(r["identical"]) == ok == (not r["error"])
        replay[r["tag"]] += ok
        if not ok:
            print("Failed bytewise replay", *key, r["different"], "linear pixels")
    print("Independent source replay, identical", dict(replay))
    for scene, seeds, boxes in [
        ("speaker_light", (365, 2027, 7919, 1709, 8867, 3209), 12),
        ("phone_dark", (365, 2027, 7919), 4),
    ]:
        for variant in ("U", "23T"):
            rows = []
            present = []
            for i, seed in enumerate(seeds):
                key = scene, str(seed), variant
                r = frames[key]
                u = frames[(scene, str(seed), "U")]
                assert all(r[k] == u[k] for k in (
                    "ticket", "cycles_sha", "cycles_noise", "cycles_hot", "ref_sha", "order"))
                assert r["order"] == ("Y,23T,U" if i % 2 else "U,23T,Y")
                assert len(gates[key]) == boxes
                assert sum(b[2] for b in gates[key]) == int(r["passed"])
                energy = all(abs(float(r[p + "bias"])) <= 2 and
                             0 <= float(r[p + "worst"]) <= 3 for p in ("", "cycles_"))
                assert flag(r["linear"]) == (energy and float(r["noise"]) <= float(r["cycles_noise"]))
                assert flag(r["speed"]) == (float(r["hot"]) <= float(r["cycles_hot"]))
                assert flag(r["all_pass"]) == (flag(r["speed"]) and flag(r["linear"])
                                                and int(r["passed"]) == boxes)
                present.extend(gates[key])
                rows.append(r)
            print(scene, variant, "median spp, noise / Cycles %, hot / Cycles ms",
                  *(round(median(float(r[k]) for r in rows), 4)
                    for k in ("mean", "noise", "cycles_noise", "hot", "cycles_hot")))
            print("  sharp or flat, RMSE, both", *map(sum, zip(*present)), "of", len(present),
                  "  linear, speed, all", *(sum(flag(r[k]) for r in rows)
                    for k in ("linear", "speed", "all_pass")), "of", len(rows))


def check_fixed(transitions):
    def key(row):
        return row["scene"], row["seed"], row.get("box", row.get("index")), row["ticket"]

    crops = records("gradient-T")
    clocks = records("gradient-T-clocks")
    frame = {(key(r), r["tag"]): r for r in crops}
    time = {key(r): r for r in clocks}
    assert len(time) == len(clocks) == 72 and len(frame) == len(crops) == 144
    for test in transitions:
        row = time[key(test)]
        old, new = (frame[key(test), tag] for tag in ("U", "T"))
        assert all(old[k] == new[k] for k in (
            "xyxy", "roi", "source", "reference", "png_cy", "cycles_dot", "cycles_sse", "reference_dot"))
        assert row["actual_order"] == ("U T G Y" if test["seed"] == "17431" else "Y G T U")
        for tag in ("U", "T", "Y"):
            assert float(row[tag+"_warm"]) == median(float(row[tag+"_warm"+x]) for x in ("1", "2"))
        for idx, crop in enumerate((old, new)):
            tag = crop["tag"]
            sharp, rmse, pair = detail(dict(crop, passed=crop["crop_only"],
                                            rmse_pass=str(int(crop["neo_sse"]) <= int(crop["cycles_sse"]))))
            outcomes = {
                "sharp_or_flat": sharp,
                "rmse": rmse,
                "pair": pair,
                "noise": float(row[tag+"_noise"]) <= float(row["Y_noise"]),
                "energy": abs(float(row[tag+"_bias"])) <= 2 and abs(float(row[tag+"_worst"])) <= 3,
                "hot": float(row[tag+"_warm"]) <= float(row["Y_warm"]),
            }
            for name, passed in outcomes.items():
                assert test[name+"_transition"][idx] == str(int(passed))


def check_repeats():
    pairs = records("extent23-pairs")
    assert len({(identity(r), r["route"]) for r in pairs}) == len(pairs) == 16
    for row in pairs:
        sizes = [int(row[f+"_count"]) for f in ("raw", "albedo", "normal")]
        assert max(sizes) <= int(row["input_count"]) <= sum(sizes)
        assert flag(row["cameras"]) and flag(row["budgets"])
        if int(row["linear_count"]):
            print("Repeated route", *identity(row), row["route"], "input / output pixels",
                  row["input_count"], row["linear_count"], "PNG peak", row["png_max"])


def check_windows():
    windows = records("window-aggregate")
    assert {r["batch"] for r in windows} == {
        "matched-P", "matched-Q", "matched-W", "gradient-T", "gradient-G", "split-G", "split-J"}
    for batch in sorted({r["batch"] for r in windows}):
        scenes = [r for r in windows if r["batch"] == batch and r["scene"] != "all"]
        total, = [r for r in windows if r["batch"] == batch and r["scene"] == "all"]
        assert len({r["scene"] for r in scenes}) == len(scenes) == 9
        for label in ("n", "base", "rmse", "projection", "flat", "pair", "lost", "speed", "together"):
            assert int(total[label]) == sum(int(r[label]) for r in scenes)
        print("Windows", batch, total["n"], "accepted detail", total["pair"],
              "lost", total["lost"], "also passes local time", total["together"])
    transitions = records("fixed-gates")
    assert len({(r["scene"], r["box"], r["seed"]) for r in transitions}) == len(transitions) == 72
    check_fixed(transitions)
    for label in ("rmse", "sharp_or_flat", "pair", "noise", "energy", "hot"):
        states = Counter(r[label + "_transition"] for r in transitions)
        assert set(states) <= {"00", "01", "10", "11"}
        print("Fixed request", label, "lost", states["10"], "gained", states["01"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Validation requires enabled assertions")
    patch = ROOT / "R23-unified-T-full.patch"
    assert hashlib.sha256(patch.read_bytes()).hexdigest() == (
        "741c27dc304ed8b7104e70b0a3e14b1fcf6bd25e65e830f0ecbed4c0959d0b9d")
    check_archived()
    check_native()
    check_windows()
    check_repeats()
