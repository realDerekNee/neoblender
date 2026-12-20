"""Recompute the common acceptance table from reported CSVs using only the Python standard library.

This verifies the arithmetic, grouping and eligibility. Re-scoring source pixels
requires the separate Blender inputs listed in REPLAY.md.
"""

import csv, sys, json, math, statistics
from pathlib import Path
from collections import defaultdict


def check(root, available=False):
    def read(name):
        with (root / name).open() as f:
            return list(csv.DictReader(f))

    manifest = json.loads((root / "build.json").read_text())
    frames = {1, 6, 11, 16, 21, 26, 31, 36, 41, 46, 51, 56, 60}
    sites = {6, 31, 36}
    assert set(manifest["frames"]) == frames and manifest["threshold"] == 74 / 139
    full = defaultdict(dict)
    for r in read("frames.csv"):
        group = full[r["scene"], r["tag"]]
        i = int(r["frame"])
        assert i in frames and i not in group
        group[i] = r
    accepted = {(r["scene"], r["tag"], int(r["frame"])): r for r in read("accepted.csv")}
    assert len(accepted) == len(read("accepted.csv"))

    def add(data, k):
        return sum(float(r[k]) for r in data)

    def passed(k, g):
        if set(g) != frames:
            return False
        if any(
            float(r[f"{a}_{field}"]) < float(r[f"floor_{a}_{field}"])
            for a in ["A", "B"]
            for field in ["psnr", "ssim", "detail"]
            for r in g.values()
        ):
            return False
        if k[0] != "perfume":
            return True
        windows = [g[i] for i in sites]
        for r in windows:
            x, y, m = [int(r[j]) for j in ["ref_glints", "glints", "matches"]]
            if not (
                0.5 * x <= y <= 1.5 * x
                and 2 * m / (y + x) >= 36 / 85
                and float(r["body_std"]) <= 4
                and float(r["body_low"]) <= 1
                and int(r["body_bright"]) <= 10
                and int(r["fog_bright"]) <= 10
            ):
                return False
        x, y, m = [add(windows, j) for j in ["ref_glints", "glints", "matches"]]
        assert x == 138
        return 0.7 * x <= y <= 1.3 * x and 2 * m / (y + x) >= 74 / 139

    candidates = defaultdict(list)
    for r in read("tiers.csv"):
        k = (r["scene"], r["tag"])
        g = full[k]
        ok = passed(k, g)
        assert (r["passed"] == "True") == ok, k
        assert len(g) == int(r["tested"])
        assert math.isclose(add(g.values(), "seconds"), float(r["seconds"]))
        if not ok:
            continue
        neo = r["engine"] == "NeoBlender"
        if neo:
            if any(x["build"] != manifest["source"] for x in g.values()):
                continue
        elif not (r["tag"].startswith("vol9-") or r["engine"].startswith("Cycles +")):
            continue
        candidates[r["scene"], neo].append((float(r["seconds"]), r["tag"]))
    ratios = read("ratios.csv")
    scenes = {n for n in ("perfume", "phone", "stage") if candidates[n, True] and candidates[n, False]}
    assert len(ratios) == len(scenes) and {r["scene"] for r in ratios} == scenes
    assert len(accepted) == 26 * len(ratios)
    if available:
        print("INCOMPLETE CAMPAIGN. Remaining scenes:", sorted({"perfume", "phone", "stage"} - scenes))
    else:
        assert len(ratios) == 3

    for r in ratios:
        n = r["scene"]
        ts = []
        for side in ("cycles", "neo"):
            secs, tag = min(candidates[n, side == "neo"])
            assert tag == r[side] and math.isclose(secs, float(r[side + "_s"]))
            for i, x in full[n, tag].items():
                a = accepted[n, tag, i]
                assert (x["file_sha"], x["target_sha"]) == (a["sha256"], a["reference"])
                assert x["seconds"] == a["seconds"] and x["path"] == a["path"]
            ts.append(secs)
        assert math.isclose(ts[0] / ts[1], float(r["ratio"]))
        print(n, "2 x 13", r["cycles"], r["neo"], round(ts[0] / ts[1], 5))
    rows = read("fresh.csv")

    def spread(tag):
        r = next(r for r in rows if r["variant"] == tag and r["stage"] == "png")
        x = list(map(float, r["samples"].split()))
        assert len(x) == 24
        return statistics.stdev(x)

    sd0, sd1 = spread("control"), spread(manifest.get("seed_variant", "new64"))
    q = next(r for r in read("paired.csv") if r["dataset"] == "fresh")
    assert math.isclose(100 * (1 - sd1 / sd0), float(q["improvement_pct"]))
    print("24 fresh seeds", round(sd0, 6), round(sd1, 6))
    print("verified", len(full), "groups and", len(accepted), "accepted timing rows")


if __name__ == "__main__":
    assert __debug__ and sys.argv[2:] in ([], ["--available"])
    check(Path(sys.argv[1]), bool(sys.argv[2:]))
