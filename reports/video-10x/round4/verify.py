"""Check exported artifacts and recompute acceptance using Python 3.11 stdlib only."""

import csv
import hashlib
import json
from math import isclose
from pathlib import Path
from statistics import mean

base = Path(__file__).resolve().parent


def table(name):
    with (base / name).open() as f:
        return list(csv.DictReader(f))


def load(name):
    return json.loads((base / name).read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def match(a, b):
    assert isclose(float(a), float(b), abs_tol=1e-8), (a, b)


def quality(scene):
    qs = table(scene + "-quality.csv")
    points = table(scene + "-frames.csv")
    good = True
    for group, pairs in [("main", [16, 59, 103, 146, 187, 229]), ("extra", [30, 76, 134, 201])]:
        for method in ["base", "new"]:
            subset = [r for r in points if r["group"] == group and r["method"] == method]
            assert sorted(int(r["frame"]) for r in subset) == [n + k for n in pairs for k in (0, 1)]
            assert sorted(int(r["frame"]) for r in subset if r["tmae"]) == [n + 1 for n in pairs]
            (row,) = [r for r in qs if r["group"] == group and r["method"] == method]
            values = []
            for k in ["psnr", "ssim", "tmae"]:
                value = mean(float(r[k]) for r in subset if r[k])
                match(value, row[k])
                values.append(value)
            if method == "base":
                ref = values
        passed = values[0] >= ref[0] - 0.3 and values[1] >= ref[1] - 0.003 and values[2] <= ref[2] * 1.1
        assert passed == (row["passed"] == "True")
        good &= passed
    return good


def verify():
    media = table("media.csv")
    assert sorted(r["path"] for r in media) == sorted(str(f.relative_to(base)) for f in base.rglob("*.mp4"))
    for r in media:
        assert digest(base / r["path"]) == r["sha256"]
        frames_expected = 60 if r["path"] in ("rapid/rejected.mp4", "rapid/repaired.mp4") else 240
        assert (r["width"], r["height"], r["nb_frames"], r["avg_frame_rate"]) == (
            "1920",
            "1080",
            str(frames_expected),
            "24/1",
        )
        match(r["duration"], frames_expected / 24)
    assert digest(base / "capture.py") == load("freeze.json")["capture"]
    inputs = {r["scene"]: r for r in table("../round3/stock.csv")}
    old = load("blind-stock.json")
    logs = [json.loads(s) for s in (base / "blind-stock.jsonl").read_text().splitlines()]
    match(old["process_s"], old["join_s"] + sum(r["process_s"] for r in logs if r["key"] in old["chunks"]))
    rechecks = [json.loads(s) for s in (base / "blind-recheck.jsonl").read_text().splitlines()]
    audit = load("blind-audit.json")
    assert digest(base / "sources/blind-64.mp4") == audit["sha256"]
    repaired = {r["key"]: r for r in rechecks if r["ok"]}
    assert set(repaired) == {r["key"] for r in rechecks}
    assert all(not r["events"] and not r["flags"] and r["code"] == 0 for r in repaired.values())
    assert {
        str(i): r["file"]
        for k, r in repaired.items()
        if k.startswith("truth")
        for i in (int(k.split("-")[1]), int(k.split("-")[1]) + 1)
    } == audit["ref_folders"]
    original = {r["key"]: r for r in logs}
    pieces = [repaired[k]["file"] if k in repaired else "../blind-" + k + ".mp4" for k in old["chunks"]]
    assert [r["file"] for r in audit["pieces"]] == pieces
    match(
        audit["success"],
        audit["join"]
        + sum(repaired[k]["process"] if k in repaired else original[k]["process_s"] for k in old["chunks"]),
    )
    match(
        audit["wall"],
        load("blind-wall.json")["wall"]
        + audit["join"]
        + sum(r["clock"] for r in rechecks if r["key"] in old["chunks"]),
    )
    for scene in ["monster", "duo", "blind"]:
        result = load(scene + "-result.json")
        assert result["sha256"] == digest(base / "sources" / (scene + "-auto.mp4"))
        if scene == "blind":
            assert result["content"] == load("freeze.json")["held_out_input"]
            match(result["stock_success"], audit["success"])
            match(result["stock_total"], audit["wall"])
        else:
            for k, r in [("stock_success", "success"), ("stock_total", "wall")]:
                match(result[k], inputs[scene][r])
        assert result["settings"] == load("freeze.json")["options"]
        runs = table(scene + "-attempts.csv")
        assert sum(float(r["clock"]) for r in runs) <= result["wall"]
        accepted = [r for r in runs if r["kept"] == "True"]
        assert set(r["file"] for r in accepted) == set(result["segments"])
        assert all(r["content"] == result["content"] for r in runs)
        assert sorted(
            i for r in accepted for i in range(int(r["first"]), int(r["first"]) + int(r["n"]))
        ) == list(range(240))
        assert len(runs) - len(accepted) == result["failed_blocks"]
        assert sum(int(r["recoveries"]) for r in runs) == len(result["recovered"])
        if scene == "duo":
            events = table("duo-recoveries.csv")
            assert {int(r["frame"]) for r in events if r["reason"] == "test rejection"} == {60, 180}
        sites = table(scene + "-surveys.csv")
        areas = [int(r["pixels"]) for r in sites if r["file"] in result["segments"]]
        assert len(areas) == 240
        match(sum(areas) / (240 * 1920 * 1080), result["coverage"])
        match(result["stock_total"] / result["wall"], result["ratio"])
        match(result["stock_success"] / result["wall"], result["clean"])
        good = quality(scene)
        print(
            scene, round(result["ratio"], 3), "quality", good, "joint pass", good and result["ratio"] >= 10
        )

    # These are separate from the original four trials.
    control = table("duo-control.csv")
    assert [int(r["frame"]) for r in control] == list(range(60, 120)) + list(range(180, 240))
    assert all((r["stressed"] == r["control"]) == (int(r["changed_pixels"]) == 0) for r in control)
    fast = load("rapid/duo-result.json")
    assert fast["content"] == load("duo-result.json")["content"]
    assert digest(base / "rapid/duo-auto.mp4") == fast["sha256"]
    match(fast["ratio"], float(inputs["duo"]["wall"]) / fast["wall"])
    match(fast["clean"], float(inputs["duo"]["success"]) / fast["wall"])
    entries = table("rapid/duo-attempts.csv")
    assert sum(float(r["clock"]) for r in entries) <= fast["wall"]
    assert [
        i
        for r in sorted((z for z in entries if z["kept"] == "True"), key=lambda z: int(z["first"]))
        for i in range(int(r["first"]), int(r["first"]) + int(r["n"]))
    ] == list(range(240))
    assert {
        int(r["frame"]) for r in table("rapid/duo-recoveries.csv") if r["reason"] == "test rejection"
    } == {60, 180}
    patches = [json.loads(line) for line in (base / "rapid/patches.jsonl").read_text().splitlines()]
    for patch in patches:
        assert any(r["file"] == patch["output"] and r["sha256"] == patch["sha256"] for r in entries)
        assert any(
            r["file"] == patch["replacement"] and int(r["first"]) == patch["frame"] and int(r["n"]) == 1
            for r in entries
        )
    assert sum(r["ok"] for r in patches) == fast["single_frame_repairs"]
    assert fast["failed_blocks"] == sum(
        int(r["n"]) > 1
        and r["kept"] != "True"
        and r["file"] not in {patch["input"] for patch in patches if patch["ok"]}
        for r in entries
    )
    assert digest(base / "sources/monster-auto.mp4") == digest(base / "../round3/sources/monster-new.mp4")
    print("additional duo", round(fast["ratio"], 3), "quality", quality("rapid/duo"))
    incident = load("rapid/incident.jsonl")
    assert incident["ok"] and incident["sha256"] == digest(base / "rapid/repaired.mp4")
    rejected = next(r for r in table("duo-attempts.csv") if r["file"] == incident["input"])
    assert rejected["kept"] == "False" and rejected["sha256"] == digest(base / "rapid/rejected.mp4")
    assert len(table("integrity.csv")) == 240
    shots = table("classroom-frames.csv")
    history = table("classroom-attempts.csv")
    assert all(int(r["n"]) == 1 and int(r["first"]) in [16, 103, 229] for r in history)
    gates = {r["method"]: r for r in table("classroom-gate.csv")}
    initial = next(k for k, r in enumerate(history) if r["kept"] == "True")
    setup = sum(float(r["clock"]) for r in history[: initial + 1]) - float(history[initial]["frame_work"])
    recovered = table("classroom-recoveries.csv") if (base / "classroom-recoveries.csv").exists() else []
    for k, row in gates.items():
        frames = [r for r in shots if r["method"] == k]
        assert sorted(int(r["frame"]) for r in frames) == [16, 103, 229]
        for f in ["psnr", "ssim", "front_mae", "right_mae", "front_mse", "right_mse"]:
            match(mean(float(r[f]) for r in frames), row[f])
        if float(row["estimate_s"]):
            match(setup, row["charged_setup"])
            trials = [r for r in history[initial:] if r["probe"] == k]
            lost = sum(
                float(e["lost"])
                for e in recovered
                if any(e["file"] == r["file"] and r["kept"] == "True" for r in trials)
            )
            match(float(row["estimate_s"]) - 79 * lost, row["once_s"])
            work = mean(float(r["frame_work"]) for r in trials if r["kept"] == "True")
            failed = sum(float(r["clock"]) for r in trials if r["kept"] != "True")
            match(work, row["mean_s"])
            match(float(row["charged_setup"]) + 240 * work + failed, row["estimate_s"])
            match(float(inputs["classroom"]["wall"]) / float(row["estimate_s"]), row["estimate_ratio"])
    passed = all(float(gates["base"][k]) >= float(gates["auto"][k]) for k in ["front_mae", "right_mae"])
    print("classroom areas", passed, "estimated ratio", round(float(gates["auto"]["estimate_ratio"]), 3))
    print(len(media), "movies verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Use python3 without -O to enable checks")
    verify()
