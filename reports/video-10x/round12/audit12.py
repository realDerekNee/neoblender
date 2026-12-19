"""CPU only. Replay unencoded gates and summarize the measured speed and quality evidence."""

import csv
import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from run12 import fingerprint, configuration, keys, times

p = Path(__file__).resolve().parent


def load(name):
    return json.loads((p / (name + ".json")).read_text())


def table(name):
    with (p / (name + ".csv")).open() as stream:
        return list(csv.DictReader(stream))


def check_handoff():
    log = [json.loads(line) for line in (p / "handoffs.jsonl").read_text().splitlines()]
    # The old locker records its finalizer even when SIGINT cancels a
    # pending request. Keep this exact unmatched line visible in the ledger.
    cancelled = {"task": "R12-cloister-truth-030", "event": "released", "at": 1797722842.902834}
    assert log[8] == cancelled and log[7]["event"] == "released"
    assert log[9]["handoff"]["previous_release_or_receipt"] >= cancelled["at"]
    log = log[:8] + log[9:]
    pairs = []
    end = 0
    for i, (a, z) in enumerate(zip(log[::2], log[1::2], strict=True)):
        assert a["event"] == "acquired" and z["event"] == "released" and a["task"] == z["task"]
        h = a["handoff"]
        gap = h["ready"] - h["previous_release_or_receipt"]
        assert h["previous_release_or_receipt"] >= end and gap >= 30
        assert a["exclusive"] and a["shlock"] and h["ready"] <= a["begin"] < z["at"]
        end = z["at"]
        if i >= 2:  # requirement introduced once the ordinary render had already exceeded 10 minutes
            held = end - a["begin"]
            assert held < 600
            pairs.append(dict(task=a["task"], wait=a["wait"], gap=gap, held=held))
    assert pairs[0]["task"] == "R12-cloister-ordinary-F220-239"
    return dict(
        count=len(pairs),
        max_s=max(x["held"] for x in pairs),
        min_cooldown_s=min(x["gap"] for x in pairs),
        total_wait_s=sum(x["wait"] for x in pairs),
    )


def replay(k):
    previous, new = load(k + "-64"), load(k)
    assert new["route"] == "ordered" and not new["veto"]
    assert [t["frame"] for t in new["early"]] == list(times)
    data = []
    with ZipFile(p / (k + "-sentinels.zip")) as archive:
        assert len(archive.namelist()) == 14 and archive.testzip() is None
        for t in new["early"]:
            n = t["frame"]
            w, h = (1920, 1080) if n == 234 else (512, 288)
            assert (t["w"], t["h"]) == (w, h)
            raw = [archive.read(f"{tag}-{n:03}.rgba") for tag in ["ordinary", "ordered"]]
            assert t["sha"] == [hashlib.sha256(x).hexdigest() for x in raw]
            assert configuration(t["jobs"][-1], 4) and not t["veto"]
            stats = fingerprint(*(np.frombuffer(x, "u1").reshape(h, w, 4) for x in raw))
            assert set(stats) == set(t["stats"])
            assert all(np.isclose(x, t["stats"][j], rtol=1e-6, atol=1e-7) for j, x in stats.items())
            assert stats["mae"] <= 0.04 and stats["centre"] <= 0.04 and stats["p999"] <= 2
            assert stats["tile"] <= 1 and stats["border"] <= 1
            data.append(dict(frame=n, **t["stats"]))
    durations = {}
    for arm, row, mode in [("base", previous, "native"), ("new", new, "candidate")]:
        jobs = [x["result"] for x in row[mode]["stock_jobs"] if x["finished"]]
        assert len(jobs) == 12 and sum(x["frames"] for x in jobs) == 240
        durations[arm] = {a: sum(x[a + "_ms"] for x in jobs) / 1e3 for a in ("trace", "post", "geometry")}
    shot = dict(preflight=data, measured_seconds=durations)
    if (p / (k + "-result.csv")).exists():
        (info,) = table(k + "-result")
        assert info["fallback"] == "False"
        values = table(k + "-frames")
        diff = {}
        for i in (16, 103, 229):
            rows = {x["method"]: float(x["roi"]) for x in values if int(x["frame"]) == i}
            diff[str(i)] = rows["new"] - rows["base"]
        assert (sum(diff.values()) <= 0) == (info["gate"] == "True")
        shot.update(central_delta=diff, passed=info["accepted"] == "True" and float(info["speed"]) > 1.0)
    return shot


if __name__ == "__main__":
    summary = {k: replay(k) for k in keys}
    if "--preview" in sys.argv:
        print({k: s["measured_seconds"] for k, s in summary.items()})
    else:
        assert all("passed" in s for s in summary.values())
        summary["handoff"] = check_handoff()
        dest = p / "audit-summary.json"
        print("primary passes", sum(summary[k]["passed"] for k in keys), "handoffs", summary["handoff"])
        if "--verify" in sys.argv:
            assert summary == load("audit-summary")
        else:
            dest.write_text(json.dumps(summary, indent=2) + "\n")
