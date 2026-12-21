"""Standard-library-only cross-check of R10 receipts. No renderer, no scene files."""

import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from statistics import median


def diagnostics(folder, batches):
    import hashlib

    assert batches["t08"]["excluded"] and batches["t10"]["excluded"]
    assert not batches["t11"]["excluded"]
    jobs = batches["t08"]["jobs"]
    with (folder / "t08-quality.csv").open() as fp:
        checks = list(csv.DictReader(fp))
    assert len(checks) == 8 and len({(r["tag"], r["build"]) for r in checks}) == 8
    for r in checks:
        assert r["use"] == "image diagnostic only" and not {"ms", "first", "trace", "denoise"} & r.keys()
        task = jobs[r["tag"] + "/" + r["build"]]
        assert task["result"]["raw"] == r["raw"] and task["result"]["png"] == r["png"]
        assert task["request"]["binary"] == r["binary"] and task["result"]["input"] == r["input"]
        assert math.isclose(float(r["avg_spp"]), task["result"]["avg_spp"])
        assert len(r["reference"]) == 64
    for scene in ("perfume_glass", "water"):
        group = [r for r in checks if r["scene"] == scene]
        assert len({r["reference"] for r in group}) == 1
        for seed in {r["seed"] for r in group}:
            a, b = sorted([r for r in group if r["seed"] == seed], key=lambda r: r["build"])
            assert a["build"] == "b14" and b["build"] == "g14c"
            assert a["input"] == b["input"] and a["spp"] == b["spp"]
            assert jobs[a["tag"] + "/b14"]["request"]["flags"] == jobs[b["tag"] + "/g14c"]["request"]["flags"]
    for tag, key, scene in (
        ("t01", "water-42-3-ba/g14a", "water"),
        ("t06", "spring-17431-3-ab/b14", "spring"),
        ("t09", "perfume_glass-2027-4-ba/g14c", "perfume"),
        ("t10", "junk-17431-3-ba/b14", "junk"),
    ):
        j = batches[tag]["jobs"][key]
        assert batches[tag]["excluded"] and any("GPU Hang" in s for s in j["events"])
        assert json.loads((folder / (scene + "-request.json")).read_text()) == j["request"]
        assert hashlib.sha256((folder / (scene + "-hang.log")).read_bytes()).hexdigest() == j["log_sha256"]
    jrec = json.loads((folder / "junk-image-only.json").read_text())
    assert batches["t11"]["details"]["junk_image_only/reference.json"] == jrec
    assert jrec["owner"] == batches["t11"]["ticket"]["pid"]
    assert batches["t11"]["ticket"]["acquired"] <= jrec["end"] <= batches["t11"]["ticket"]["finished"]
    assert jrec["t10_candidate"]["raw"] == batches["t10"]["jobs"]["junk-17431-3-ba/g14c"]["result"]["linear"]
    with (folder / "identity.csv").open() as fp:
        for r in csv.DictReader(fp):
            pair = []
            for side in ("left", "right"):
                k, b = r[side].split("-")
                (result,) = [
                    j["result"]
                    for path, j in batches[k]["jobs"].items()
                    if path.startswith(r["scene"] + "-") and path.endswith("/" + b)
                ]
                pair.append(result)
            for ext, field in [("png", "png"), ("f32", "raw")]:
                assert str(pair[0][field] == pair[1][field]) == r["identical_" + ext]
    print("verified 8 image-only rows, FIFO reference owner, identity controls and 4 R10 fault logs")


def verify(folder):
    builds = json.loads((folder / "builds.json").read_text())
    with (folder / "metrics.csv").open() as fp:
        rows = list(csv.DictReader(fp))
    batches = json.loads((folder / "evidence.json").read_text())
    with (folder / "queue.csv").open() as fp:
        queue = {r["ticket"]: r for r in csv.DictReader(fp)}
    assert queue.keys() == batches.keys()
    keys = set()
    previous = None
    for key, batch in batches.items():
        ticket = batch["ticket"]
        jobs = batch["jobs"]
        pid = ticket["pid"]
        assert 0 < ticket["held"] < 300
        assert float(queue[key]["held_s"]) == ticket["held"] and int(queue[key]["pid"]) == pid
        assert (queue[key]["timing"] == "excluded") == batch["excluded"]
        assert all(queue[key][k + "_utc8"] == ticket[k] for k in ("joined", "acquired", "finished"))
        joined, start, end = [datetime.fromisoformat(ticket[k]) for k in ("joined", "acquired", "finished")]
        assert joined <= start <= end and (not previous or previous <= joined)
        assert abs((end - start).total_seconds() - ticket["held"]) <= 1.01
        previous = end
        first, last = batch["fifo_log_pst"]
        assert " take " in first and " free " in last
        assert all("pid " + str(pid) + " " in x for x in (first, last))
        assert all(j["request"]["owner"] == pid for j in jobs.values())
        if batch.get("excluded") and key != "t01":
            assert not any(row["ticket"] == key for row in rows)
            assert any(
                any(s.startswith(("DISCARD", "Discard:")) for s in job["events"]) for job in jobs.values()
            )
            print(key, "excluded in full")
            continue
        for req in ticket["completed"]:
            if req.startswith("water_ref:"):
                for stage in ("chunk0", "chunk2048", "chunk4096", "chunk6144", "combine"):
                    ref = jobs["water_ref/" + stage]["result"]
                    assert ref["seed"] == 117 and ref["spp"] == (8192 if stage == "combine" else 2048)
                continue
            tag = req.replace(":", "-")
            pair = [x for x in rows if x["ticket"] == key and x["tag"] == tag]
            assert [x["build"] for x in pair] == ["b14", ticket["build"]]
            a, b = pair
            if batch.get("excluded"):
                assert a["scope"] == b["scope"] == "retired"
            for f in ("spp", "seed", "scene", "input", "w", "h", "scope", "reference"):
                assert a.get(f) == b.get(f)
            opts = None
            for line in pair:
                stem = tag + "/" + line["build"]
                j = jobs[stem]
                r = j["result"]
                meta = j["request"]
                exe = Path(meta["command"][0]).name
                assert line["raw"] == r["raw"] and line["png"] == r.get("png", "")
                assert line["binary"] == builds[line["build"]]["artifacts"][exe] == meta["binary"]
                assert (
                    r["input"] == line["input"]
                    and r["spp"] == int(line["spp"])
                    and r["seed"] == int(line["seed"])
                )
                assert not any("GLASS_SURVIVAL" in k for k in meta["flags"])
                assert not any("DISCARD" in v or "GPU Hang" in v for v in j["events"])
                if opts is not None:
                    assert opts == meta["flags"]
                opts = meta["flags"]
                if "ms" in r:
                    frames = [
                        x + y + z["ms"]
                        for x, y, z in zip(r["row"]["ms"], r["row"]["handoff_ms"], r["post"]["rows"])
                    ]
                    assert frames == r["ms"]
                    hot = frames[1:]
                else:
                    hot = r.get("hot", {}).get("ms", [])
                if hot:
                    assert math.isclose(median(hot), float(line["ms"]), abs_tol=1e-7)
                else:
                    assert not line.get("ms")
                assert line["same_raw"] == str(a["raw"] == b["raw"])
                if line["png"]:
                    assert line["same_png"] == str(a["png"] == b["png"])
                if line.get("same_linear"):
                    assert line["same_linear"] == str(
                        (a.get("linear") or a["raw"]) == (b.get("linear") or b["raw"])
                    )
                keys.add((key, stem))
            label = (
                "%.2f%%" % ((float(b["ms"]) / float(a["ms"]) - 1) * 100) if b.get("ms") else "identity only"
            )
            print(key, tag, b["scope"], "equal=" + b["same_raw"], "excluded" if batch["excluded"] else label)
    assert len(keys) == len(rows)
    diagnostics(folder, batches)
    print("verified", len(batches), "tickets", len(rows) // 2, "pairs")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "r10-results")
