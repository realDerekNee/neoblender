"""Recompute the R8 numerical thresholds and all published pairings from the CSVs only.

Accept an exported proof directory. Does not read renderer source or any blind material.
"""

from collections import defaultdict
from pathlib import Path
from math import isclose
import csv
import json
import sys

frames = set(range(1, 57, 5)) | {60}
scenes = ("phone", "stage", "perfume")
fields = ("psnr", "ssim", "detail")


def verify(out):
    def read(name):
        with (out / (name + ".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    scenes_by_frame = {(x["scene"], int(x["frame"])): x for x in read("scene-check")}
    assert set(scenes_by_frame) == {(n, i) for n in scenes for i in frames} | {("crescent", 36)}
    data = defaultdict(dict)
    raw = [json.loads(s) for s in (out / "raw.jsonl").read_text().splitlines()]
    cyc = {x["path"]: x for x in raw}
    assert len(cyc) == len(raw)
    neo = {x["path"]: x for x in map(json.loads, (out / "native.jsonl").read_text().splitlines())}
    stamp = json.loads((out / "freeze.json").read_text())["source"]
    for x in read("scores"):
        n, i, eng, label = x["scene"], int(x["frame"]), x["engine"], x["setting"]
        assert n in scenes and i in frames and eng in {"neo", "cycles"}
        assert x["target_sha"] == scenes_by_frame[n, i]["reference_sha"]
        assert "anonymous" not in x["path"] and "v7-test-" not in x["path"]
        if eng == "cycles":
            sample = cyc.pop(x["path"])
            assert (n, i, int(x["cap"])) == (sample["scene"], sample["frame"], sample["max_spp"])
            assert (sample["indirect"], sample["blur"], sample["glossy"]) == (10, 1, 4)
            assert sample["denoiser"] == "OPENIMAGEDENOISE" and sample["adaptive"]
            assert sample["render_s"] == float(x["time_s"]) and sample["png_s"] == float(x["through_png_s"])
        else:
            sample = neo.pop(x["path"])
            assert (n, i, int(x["cap"]), label) == (
                sample["scene"],
                int(sample["name"]) + 1,
                sample["spp"],
                sample["setting"],
            )
            assert sample["total"] / 1000 == float(x["time_s"])
            assert sample["png"] / 1000 == float(x["through_png_s"])
            if label.startswith("pilot"):
                assert x["version"] == stamp
        group = data[n, eng, label]
        assert i not in group and float(x["through_png_s"]) >= float(x["time_s"]) > 0
        margins = []
        for metric in fields:
            gap = min(float(x[t + "_" + metric]) - float(x["floor_" + t + "_" + metric]) for t in "AB")
            assert abs(gap - float(x["margin_" + metric])) < 1e-6
            margins.append(round(gap, 6))
        assert x["numeric"] == str(min(margins) >= 0)
        group[i] = x
    assert not cyc and not neo

    good = defaultdict(list)
    sums = {}
    tiers = read("tiers")
    assert len(tiers) == len(data)
    for x in tiers:
        n, eng, label = key = x["scene"], x["engine"], x["setting"]
        group = data[key]
        bad = {i for i, row in group.items() if row["numeric"] == "False"}
        assert set(map(int, x["failed_frames"].split())) == bad
        assert set(map(int, x["missing_frames"].split())) == frames - group.keys()
        ok = not bad and group.keys() == frames
        assert x["passed"] == str(ok)
        assert int(x["numeric"]) == len(group) - len(bad)
        for field in ["time_s", "through_png_s"]:
            sums[key, field] = sum(float(r[field]) for r in group.values())
            assert isclose(float(x[field]), sums[key, field])
        if ok:
            good[n, eng].append(label)

    pairs = read("cost-ratios")
    pending = {(n, cy, nb) for n in scenes for cy in good[n, "cycles"] for nb in good[n, "neo"]}
    assert all(good[n, k] for n in scenes for k in ("neo", "cycles"))
    for x in pairs:
        n, cy, nb = x["scene"], x["cycles"], x["neo"]
        pending.remove((n, cy, nb))
        assert int(x["samples"]) == 13 and x["blind_approved"] == "False"
        for field, metric in (("time_s", "numeric_ratio"), ("through_png_s", "through_png_ratio")):
            assert isclose(float(x[metric]), sums[(n, "cycles", cy), field] / sums[(n, "neo", nb), field])
    assert not pending
    for n in scenes:

        def fastest(eng):
            return min((sums[(n, eng, l), "time_s"], l) for l in good[n, eng])

        (a, c), (b, p) = fastest("cycles"), fastest("neo")
        print(n, c, p, round(a, 3), round(b, 3), round(a / b, 4))
    print(
        "validated",
        sum(map(len, data.values())),
        "frames",
        len(data),
        "settings",
        len(pairs),
        "numeric pairings",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify(Path(sys.argv[1]))
