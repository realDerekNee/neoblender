"""Freeze R10 measurement receipts only, never performance code or live score data.

Run from the dedicated integrated worktree after ten_analyze.py. No GPU
calls, image processing or reference creation. A rejected row stays rejected.
"""

import csv
import datetime as dt
import re
import shutil
import sys
from pathlib import Path

import ten_pair as t

DATA = t.target / "paired"
PUBLIC = t.home / "caustics/glass/r10"
RECORDS = Path(__file__).resolve().parent / "r10-results"
QUEUE = t.home.parent / ".gpu-queue/log.txt"
ARTIFACTS = ("gpu_bench", "instanced", "libnbmesh.dylib", "production", "volume_frames", "volume_ir")


def builds():
    source = {
        Path(p).name: s
        for s, p in (line.split() for line in (t.release / "bench.sha256").read_text().splitlines())
    }
    records = {}
    for tag in ("b14", "g14a", "g14b", "g14c"):
        folder = t.target / tag
        f = t.read(folder / "features.json")
        t.policy.require_build(f)
        assert (folder / "head.txt").read_text().strip() == t.HEAD
        binaries = {key: t.sha(folder / key) for key in ARTIFACTS}
        if tag == t.BASE:
            assert all(source[k] == v for k, v in binaries.items())
        records[tag] = {
            "base": t.HEAD,
            "patch": t.sha(folder / "change.diff"),
            "features": f,
            "artifacts": binaries,
        }
    assert records["g14c"]["patch"] == "a5c6f61629516cebbe012d547f827b6cb49b33508887f6a4e3b00b6dd32e88ac"
    records["g14c"].update(
        local_only="354af564d998ec2891bfbc244b85b2cf4131d35d",
        parent="ba3f65a0ea52ba98bf2113053f3c673258495bd3",
    )
    return records


def archive(ticket, queue):
    base = DATA / ticket
    owner = t.read(base / "ticket.json")
    assert owner["head"] == t.HEAD and owner["held"] < 300
    pid = owner["pid"]
    start, end = [dt.datetime.fromisoformat(owner[k]) for k in ("acquired", "finished")]
    lines = [s for s in queue if s.endswith("nb-caustics R10 " + ticket) and "pid " + str(pid) + " " in s]
    assert len(lines) == 2 and "take " in lines[0] and "free " in lines[1]
    logs = {}
    for p in sorted(base.glob("**/request.json")):
        req = t.read(p)
        assert req["owner"] == pid and start <= dt.datetime.fromisoformat(req["start"]) <= end
        d = p.parent
        log = d / "run.log"
        raw = log.read_text()
        key = str(d.relative_to(base))
        assert not re.search(r"NB_(GLASS|SURVIVAL)", str(req["flags"]))
        events = [
            s.strip()
            for s in raw.splitlines()
            if re.search(
                r" lock \d+ |DISCARD|Discard:|^NB_SCENE_EFFECTIVE |GPU Hang|Metal retry|kIOGPU|"
                r"node_graph.Unsupported:|panicked at |^Error:|^ValueError:|^RuntimeError:",
                s,
            )
        ]
        result = t.read(d / "result.json") if (d / "result.json").is_file() else None
        logs[key] = {"request": req, "log_sha256": t.sha(log), "events": events, "result": result}
    details = {
        str(p.relative_to(base)): t.read(p)
        for p in base.glob("*/*.json")
        if p.name in ("capture.json", "reference.json", "volume-controls.json")
    }
    csvfile = base / "metrics.csv"
    measured = []
    contended = any(
        any(s.startswith(("DISCARD", "Discard:")) for s in item["events"]) for item in logs.values()
    )
    if contended and ticket != "t01":
        # Never promote earlier pairs from a rejected mixed-use ticket.
        return {
            "ticket": owner,
            "fifo_log_pst": lines,
            "details": details,
            "jobs": logs,
            "excluded": True,
        }, []
    if csvfile.exists():
        with csvfile.open() as f:
            measured = list(csv.DictReader(f))
    assert len(measured) == 2 * sum(not v.startswith("water_ref:") for v in owner["completed"])
    for left, right in zip(measured[::2], measured[1::2]):
        assert left["build"] == t.BASE and right["build"] == owner["build"]
        assert left["tag"] == right["tag"] and left["input"] == right["input"]
        a, b = [logs[r["tag"] + "/" + r["build"]] for r in (left, right)]
        assert a["request"]["flags"] == b["request"]["flags"]
        assert all((" lock " + str(pid) + " ") in " ".join(x["events"]) for x in (a, b))
        for entry, row in zip((a, b), (left, right)):
            assert entry["request"]["binary"] == row["binary"]
            assert entry["result"]["raw"] == row["raw"]
    return {
        "ticket": owner,
        "fifo_log_pst": lines,
        "details": details,
        "jobs": logs,
        "excluded": ticket == "t01",
    }, measured


def main(args):
    assert args and len(set(args)) == len(args) and all(re.fullmatch("t[0-9]+", k) for k in args)
    logs = QUEUE.read_text().splitlines()
    evidence = {}
    data = []
    for key in args:
        entry, rows = archive(key, logs)
        evidence[key] = entry
        data += rows
    for row in data:
        row["scope"] = (
            "retired"
            if row["ticket"] == "t01"
            else "initial"
            if row["build"] == "g14b" or row["ticket"] == "t02"
            else "supplement"
            if "_prod-" in row["tag"] or row["scene"] == "water"
            else "default"
        )
    t.write(RECORDS / "builds.json", builds())
    t.write(RECORDS / "evidence.json", evidence)
    with (RECORDS / "metrics.csv").open("w") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=list(
                dict.fromkeys(["scope", "ticket", "scene", "build", "seed"] + [k for a in data for k in a])
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(data)
    with (RECORDS / "queue.csv").open("w") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "ticket",
                "pid",
                "joined_utc8",
                "acquired_utc8",
                "finished_utc8",
                "held_s",
                "build",
                "timing",
                "events",
            ]
        )
        for tag, batch in evidence.items():
            meta = batch["ticket"]
            events = []
            for path, job in batch["jobs"].items():
                log = "\n".join(job["events"])
                reason = None
                if "GPU Hang" in log:
                    reason = "Metal Hang"
                elif "node_graph.Unsupported" in log or "linked light Light controlled falloff" in log:
                    reason = "export rejected"
                elif "DISCARD" in log or "Discard:" in log:
                    reject = "\n".join(s for s in job["events"] if s.startswith(("DISCARD", "Discard:")))
                    reason = "competition " + ",".join(
                        sorted(set(re.findall("ffmpeg|Blender|build-script-build", reject)))
                    )
                if reason:
                    events.append(path + " " + reason)
            status = (
                "excluded" if batch["excluded"] else ("reference only" if tag == "t11" else "initial only")
            )
            writer.writerow(
                [
                    tag,
                    *[meta[k] for k in ("pid", "joined", "acquired", "finished", "held", "build")],
                    status,
                    " | ".join(events),
                ]
            )
    for name in ("builds.json", "evidence.json", "metrics.csv", "queue.csv"):
        shutil.copyfile(RECORDS / name, PUBLIC / name)
    print(
        "receipts",
        len(evidence),
        "paired rows",
        len(data) // 2,
        "jobs",
        sum(len(t["jobs"]) for t in evidence.values()),
    )


if __name__ == "__main__":
    main(sys.argv[1:])
