"""The R12 grader with additional receipt checks for the interrupted control and its reference stream."""

import sys
import hashlib
import subprocess
from pathlib import Path

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r12"
sys.path.insert(0, str(p.parent / "round11"))
import grade11 as prior  # noqa: E402

g = prior.g
prior.p = g.p = p
g.r = r
read = prior.read
keys = ("attic", "cone", "cloister")
times = [5, 45, 89, 111, 156, 205, 234]


def audit(k):
    a, c = read(k + "-64"), read(k)
    lock = read(k + "-lock")
    if "sessions" in lock and len(lock["sessions"]) == 13:
        assert k == "cloister"
        sessions = lock["sessions"]
        assert sessions == read(k + "-sessions")
        assert lock["begin"] == sessions[0]["begin"] and lock["end"] == sessions[-1]["end"]
        assert lock["wall"] == sum(m["wall"] for m in sessions)
        timeline = ["ordered", "ordinary", "ordinary-F220-239"] + [
            f"truth-{x:03}" for x in [16, 30, 59, 76, 103, 134, 146, 187, 201, 229]
        ]
        for i, (m, phase) in enumerate(zip(sessions, timeline, strict=True)):
            prior.q.check_lock(m)
            assert m["task"] == "R12-cloister-" + phase
            assert m["begin"] >= m["handoff"]["ready"] >= m["handoff"]["previous_release_or_receipt"] + 30
            if i >= 2:
                assert m["deadline_s"] == 540 and m["wall"] < 600
        assert sessions[1]["interrupted"] and all(
            y["begin"] - x["end"] >= 30 for x, y in zip(sessions, sessions[1:])
        )
        assert (
            c["wall"] <= sessions[0]["wall"] + 0.05
            and a["wall"] == sessions[1]["wall"] + sessions[2]["wall"]
        )
        assert sum(m["wall"] for m in sessions[3:]) == read(k + "-ref256")["wall"]
        post = read(k + "-decoded-checks")
        assert post["base"] == a["native"]["checks"] and not post["new"]["veto"]
        assert "decoded" in a["native"]["check_domain"]
    elif "sessions" in lock:
        sessions = lock["sessions"]
        assert sessions == read(k + "-sessions") and len(sessions) == 3
        assert lock["begin"] == sessions[0]["begin"] and lock["end"] == sessions[-1]["end"]
        assert lock["wall"] == sum(m["wall"] for m in sessions)
        for m, receipt, phase in zip(
            sessions, [c, a, read(k + "-ref256")], ["ordered", "ordinary", "truth"], strict=True
        ):
            prior.q.check_lock(m)
            assert m["task"] == "R12-" + k + "-" + phase
            assert receipt["wall"] <= m["wall"] + 0.05
            assert m["begin"] >= m["handoff"]["ready"] >= m["handoff"]["previous_release_or_receipt"] + 30
        assert all(y["begin"] - x["end"] >= 30 for x, y in zip(sessions, sessions[1:]))
    else:
        prior.q.check_lock(lock)
    assert a["wall"] + c["wall"] + read(k + "-ref256")["wall"] <= lock["wall"] + 0.05
    return delivery(k, a, c)


def delivery(k, a, c):
    assert a["route"] == "ordinary" and not a["auto"] and c["auto"]
    assert [x["frame"] for x in c["early"]] == times
    assert a["discount"] == sum(j["seconds"] for j in a["native"]["stock_jobs"] if not j["finished"])
    base = a["native"]
    ok = prior.validate_receipts(k + "-64", base)
    selected = c["route"] == "ordered"
    test = c["candidate"] if selected else c["native"]
    if selected:
        assert not c["veto"] and not any(x["veto"] for x in c["early"])
        assert all(
            len(j["config"]) == 20 and all(s == 4 and mask > 0 for s, mask in j["config"])
            for j in test["stock_jobs"]
            if j["finished"]
        )
    else:
        assert c["veto"]
        if "candidate" in c:
            prior.validate_receipts(k + "-rejected", c["candidate"])
    ok = prior.validate_receipts(k, test) and ok
    assert a["sha"] == base["sha"] and c["sha"] == test["sha"]
    assert not any(x["config"] for x in base["stock_jobs"])

    def repeats(jobs):
        return sum(len(j["retries"]) + int(not j["finished"]) for j in jobs)

    ajobs = [j for probe in c["early"] for j in probe["jobs"]] + [
        j for slot in ["candidate", "native"] if slot in c for j in c[slot]["stock_jobs"]
    ]
    ordinary = a["wall"] - a["discount"]
    matches = sum(
        x["sha"] == y["sha"]
        for left, h in zip(base["groups"], test["groups"], strict=True)
        for x, y in zip(left["frames"], h["frames"], strict=True)
    )
    return dict(
        scene=k,
        route=c["route"],
        fallback=not selected,
        identical_raw=matches,
        identical_groups=sum(
            x["sha"] == y["sha"] for x, y in zip(base["groups"], test["groups"], strict=True)
        ),
        base=ordinary,
        base_wall=a["wall"],
        wall=c["wall"],
        speed=ordinary / c["wall"],
        both=a["wall"] / c["wall"],
        preflight=c["preflight_s"],
        base_retries=repeats(base["stock_jobs"]),
        retries=repeats(ajobs),
        continuous=ok,
    )


def execute(verify):
    frozen = read("freeze")
    for path, digest in frozen["source"].items():
        if Path(path).name in (
            "run12.py",
            "grade12.py",
            "bench.py",
            "grade10.py",
            "grade11.py",
            "gpu_guard.py",
            "locknotify.py",
        ):
            # Original measurement harness, before migration to the host FIFO.
            raw = subprocess.check_output(["git", "show", "b6fda92:" + path], cwd=p.parents[2])
            assert hashlib.sha256(raw).hexdigest() == digest, path
        elif path.startswith("crates/"):
            if prior.defsha(p.parents[2] / path) != digest:
                raw = subprocess.check_output(
                    ["git", "show", frozen["engine_commit"] + ":" + path], cwd=p.parents[2]
                )
                assert hashlib.sha256(raw).hexdigest() == digest, path
        else:
            assert prior.defsha(p.parents[2] / path) == digest, path
    g.audit = audit
    g.references = prior.reference
    subset = [k for k in keys if k in sys.argv] or keys

    def interval(k):
        if (p / (k + "-lock.json")).exists():
            return read(k + "-lock")
        assert k == "cloister" and (p / "cloister-partial-result.csv").exists()
        sessions = read(k + "-sessions")
        return {"begin": sessions[0]["begin"], "end": sessions[-1]["end"], "partial": True}

    records = {k: interval(k) for k in subset}
    intervals = sorted(records.values(), key=lambda m: m["begin"])
    assert all(a["end"] <= b["begin"] for a, b in zip(intervals, intervals[1:]))
    for k in subset:
        if records[k].get("partial"):
            print(k, "ungraded: verifying original partial pairs only", flush=True)
            subprocess.run([sys.executable, p / "partial12.py", "--verify"], check=True)
        else:
            g.score(k, verify)


if __name__ == "__main__":
    execute("--verify" in sys.argv)
