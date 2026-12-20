"""Check repeatability and separate device work from pacing on the same hot frames."""

import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from physics_r2_report import read
from trace_pair162 import SCENE, g, pm
from trace_repeat167 import compare
from trace_score161 import load, save

SHAPE = (720, 1280, 3)


def reread(v):
    path = Path(v["file"])
    assert pm.digest(path) == v["sha"]
    if v["raw"]:
        assert pm.digest(path.with_suffix(".raw")) == v["raw"]
    log = (path.parent / "gpu.log").read_text()
    sections = log.split("nb: ray limits traversal=")
    assert len(sections) == 5 and "NB_TIMED_LINEAR 4" in sections[-1]
    stops = re.findall(r"nb: active (\d+)/921600 after (\d+)", sections[-2])
    if v["scene"] == SCENE:
        assert len(stops) == 10
    msg = load(path.parent / "receipt.json")
    msg["flags"].pop("BENCH_DUMP_LINEAR")
    im = np.fromfile(path, "<f4").reshape(SHAPE)
    assert np.isfinite(im).all()
    return im, stops, msg["flags"]


def audit(root):
    d = root / "round162"
    pairs = defaultdict(list)
    for v in read(d / "cases.csv"):
        if v["scene"] in g.PRODUCTS:
            pairs[v["scene"], v["seed"], v["arm"]].append(v)
    repeat = []
    for (k, s, arm), items in sorted(pairs.items()):
        u, v = items
        assert {u["order"], v["order"]} == {"AB", "BA"} and u["owner"] == v["owner"]
        a, stops, flags = reread(u)
        b, other, flags2 = reread(v)
        assert flags == flags2
        line = compare(a, b, SHAPE)
        assert (line["nonzero_pixels"] == 0) == (u["sha"] == v["sha"])
        repeat.append(
            {
                "scene": k,
                "source": u["source"],
                "seed": s,
                "arm": arm,
                "same_raw": u["raw"] == v["raw"] if u["raw"] and v["raw"] else "",
                "same_activity": stops == other if stops else "",
                **line,
            }
        )
    assert len(repeat) == 12
    save(d / "repeat.csv", repeat)
    terms = []
    hot = [r for r in read(d / "safety.csv") if r["timed"] == "True"]
    for v in read(d / "pairs.csv"):
        k = v["scene"]
        if k not in g.PRODUCTS:
            continue
        row = {z: v[z] for z in ("scene", "source", "seed", "order", "pair")}
        fields = ("ms", "gpu_ms", "trace_ms", "outside_gpu", "post_other", "commands")
        for arm in "AB":
            group = [
                r
                for r in hot
                if r["scene"] == k and r["pair"] == v["pair"] and r["arm"] == arm
            ]
            assert {r["frame"] for r in group} == {"1", "2", "3"} and all(
                r["source"] == v["source"] for r in group
            )
            for r in group:
                r["outside_gpu"] = float(r["trace_ms"]) - float(r["gpu_ms"])
                r["post_other"] = float(r["ms"]) - float(r["trace_ms"])
            for f in fields:
                row[arm + "_" + f] = median(float(r[f]) for r in group)
            assert row[arm + "_ms"] == float(v[arm.lower()])
        for f in fields:
            row["delta_" + f] = row["B_" + f] - row["A_" + f]
        terms.append(row)
    assert len(terms) == 12
    save(d / "costs.csv", terms)
    for k in sorted({x["scene"] for x in terms}):
        for order in ["AB", "BA", None]:
            z = [
                x
                for x in terms
                if x["scene"] == k and (not order or x["order"] == order)
            ]
            print(
                k, order, [round(median(q["delta_" + f] for q in z), 3) for f in fields]
            )


if __name__ == "__main__":
    audit(Path(sys.argv[1]).resolve())
