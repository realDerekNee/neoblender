"""Verify the chain between complete RGBA input frames and continuous encoded films."""

import json
import sys
from statistics import mean
import numpy as np
from gate8 import p, assess6, table, save, count_paths

N = 1920 * 1080


def compare(name, rows, verify):
    path = p / (name + ".csv")
    if not verify:
        save(path, rows)
        return
    for prior, row in zip(table(path), rows, strict=True):
        for k, v in row.items():
            if prior[k] != str(v):
                assert abs(float(prior[k]) - float(v)) < 1e-6, (name, k, v)


def check_file(path):
    log = json.loads(path.read_text())
    tag = log["tag"]
    scene = log["scene"]
    config = tag.removesuffix("_retry")
    (gate,) = table(p / (config + "-gate.csv"))
    assert gate["tag"] == config and gate["scene"] == scene
    assert gate["quality" if scene == "classroom" else "passed"] == "True"
    trials = list(map(json.loads, (p / (config + ".jsonl")).read_text().splitlines()))
    assert {v["program"] for v in trials} == {log["program"]}
    assert all(f"{x['radius']},{x['variant']}" == log["variant"] for x in trials)
    wall = log["wall"]
    attempts = log["attempts"]
    enc = log["parts"]
    assert [v["start"] for v in enc] == list(range(0, 240, 20))
    assert 0 <= wall - log.get("pre_encode", log["trace_wall"]) - sum(s["seconds"] for s in enc) < 2
    assert sum(a["wall"] for a in attempts) <= log["trace_wall"]
    expected = []
    joins = []
    movement = table(p / (tag + "-movement.csv"))
    assert [int(v["frame"]) for v in movement] == list(range(1, 240))
    assert sum(int(v["injected"]) for v in attempts) == int(tag.endswith("_retry"))
    for j, a in enumerate(attempts):
        assert a["index"] == j and a["first"] == len(expected)
        assert bool(a["code"]) == (j != len(attempts) - 1)
        if a.get("ticks"):
            samples = [x for x in a["ticks"] if x["phase"] == "sample"]
            first = max(0, a["first"] - int(log["variant"].split(",")[0]))
            assert [x["frame"] for x in samples] == list(range(first, first + len(samples)))
            assert sum(x["seconds"] for x in a["ticks"]) <= a["wall"]
            if not a["code"]:
                (event,) = a["stats"]
                for k, duration in enumerate(event["path_seconds"]):
                    total = sum(x["seconds"] for x in a["ticks"] if x["frame"] == first + k)
                    assert abs(total - duration) < 1e-7
                assert all(x["ok"] for x in a["ticks"])
        good = a["frames"]
        if a["code"] and len(expected) + good == 240:
            good -= 1
        expected.extend([[f"attempt-{j}.rgba", k] for k in range(good)])
        if a["injected"]:
            assert len(expected) == 120 and a["code"] == -15
        if a["code"] and good > 0 and len(expected):
            t = len(expected)
            for k in list(movement[0])[1:]:
                if k not in ("delta", "front", "window", "metal_delta"):
                    continue
                value = float(movement[t - 1][k])
                others = [float(v[k]) for v in movement if 0 < abs(int(v["frame"]) - t) <= 6]
                joins.append(
                    dict(
                        tag=tag,
                        frame=t,
                        kind="deliberate" if a["injected"] else "natural",
                        region=k,
                        delta=value,
                        median=np.median(others),
                        ratio=value / np.median(others),
                    )
                )
    assert len(expected) == 240
    if log.get("scan"):
        from repair8 import flagged

        with np.load(p / (tag + "-checks.npz")) as data:
            decisions = [flagged(x) for x in data["inputs"]]
            assert [x[0] for x in decisions] == log["scan"] and not decisions[-1][0]
        fixed = []
        for entry in log["repairs"]:
            if entry["code"]:
                continue
            (e,) = entry["stats"]
            i = entry["frame"]
            assert e["start"] == max(0, i - e["radius"]) and [o["frame"] for o in e["outputs"]] == [i]
            fixed.append(i)
            expected[i] = [entry["name"], 0]
        assert fixed == [i for group in log["scan"] for i in group]
        assert sum(x["wall"] for x in log["repairs"]) <= log["pre_encode"] - log["trace_wall"]

    assert expected == [row for part in enc for row in part["inputs"]]
    latest = attempts[-1]
    (event,) = latest["stats"]
    assert latest["first"] == event["outputs"][0]["frame"]
    assert event["start"] == max(0, latest["first"] - event["radius"])
    assert [a["frame"] for a in event["outputs"]] == list(range(latest["first"], 240))
    assert len(event["path_seconds"]) == len(event["bins"]) == 240 - event["start"]
    assert event["packet_bytes"] == sum(event["secondary_bytes"]) + event["primary_bytes"]
    emitted = latest["first"] - event["start"]
    for k, counts in enumerate(event["bins"]):
        count_paths(log["variant"].split(",")[1], counts, k >= emitted)
    bins = event["bins"][emitted:]
    assert len(bins) == 240 - latest["first"]
    quality = table(p / (tag + "-quality.csv"))
    checks = {v["group"]: v["passed"] == "True" for v in quality if v["method"] == "new"}
    assert set(checks) == {"main", "extra", "gate"}
    stock = assess6.stock_time[scene]
    primary = {}
    repeated = lost = 0.0
    if all("ticks" in a for a in attempts) and scene == "blind":
        for a in attempts:
            for x in a["ticks"]:
                if not x["ok"]:
                    lost += x["seconds"]
                elif x["frame"] in primary:
                    repeated += x["seconds"]
                else:
                    primary[x["frame"]] = x["seconds"]
        assert sorted(primary) == list(range(240))
    result = dict(
        tag=tag,
        unique_path=sum(primary.values()) if primary else "",
        repeated_path=repeated if primary else "",
        failed_path=lost if primary else "",
        scene=scene,
        wall=wall,
        speed=float(stock["success"]) / wall,
        both=float(stock["wall"]) / wall,
        attempts=len(attempts),
        trace=log["trace_wall"],
        encode=wall - log.get("pre_encode", log["trace_wall"]),
        checks_and_repairs=log.get("pre_encode", log["trace_wall"]) - log["trace_wall"],
        interventions=len(log.get("repairs", [])),
        last_first=latest["first"],
        last_n=len(bins),
        last_path=mean(event["path_seconds"][emitted:]),
        last_spp=mean(x[3] / N for x in bins),
        last_repair=mean(x[2] / (4 * N) for x in bins) if scene == "classroom" else 0.0,
        last_refresh=mean(event["refresh"][emitted:]),
        path_sum=sum(event["path_seconds"]),
        all_path=sum(x["seconds"] for a in attempts for x in a["ticks"])
        if all("ticks" in a for a in attempts)
        else "",
        last_geometry=mean(event["visibility_seconds"][emitted:]),
        last_resolve=mean(row["resolve"] for row in event["outputs"]),
        last_nn_write=mean(row["total"] - row["resolve"] for row in event["outputs"]),
        mean_delta=mean(float(v["delta"]) for v in movement),
        **checks,
    )
    return result, joins


if __name__ == "__main__":
    files = sorted(p.glob("*-video.json"))
    assert files
    results = []
    joins = []
    for file in files:
        row, seams = check_file(file)
        results.append(row)
        joins.extend(seams)
        print(
            row["tag"],
            round(row["wall"], 2),
            round(row["speed"], 4),
            row["attempts"],
            row["main"],
            row["extra"],
            row["gate"],
        )
    compare("delivery", results, "--verify" in sys.argv)
    if joins:
        compare("seams", joins, "--verify" in sys.argv)
    groups = [table(f)[0] for f in sorted(p.glob("*-gate.csv"))]
    rows = [
        {
            k: item[k]
            for k in (
                "tag",
                "scene",
                "psnr",
                "ssim",
                "spp",
                "path",
                "geometry",
                "resolve",
                "post",
                "failed",
                "estimated",
                "speed",
                "quality",
                "passed",
            )
        }
        for item in groups
    ]
    compare("probes", rows, "--verify" in sys.argv)
