"""Use the R9 evaluator verbatim; isolate its film, receipt and reference readers."""

from pathlib import Path
import json
import hashlib
import subprocess
import sys

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r11"
sys.path.insert(0, str(p.parent / "round10"))
import grade10 as q  # noqa: E402

g = q.g
g.p = p
g.r = r
keys = ("pendant", "tea", "quay")


def read(k):
    return json.loads((p / (k + ".json")).read_text())


defsha = q.sha


def validate_receipts(name, v):
    assert v["tag"] == name and v["sha"] == defsha(p / (name + ".mp4"))
    rows = [a for h in v["groups"] for a in h["frames"]]
    assert len(v["groups"]) == 12 and [a["frame"] for a in rows] == list(range(240))
    assert len(v["checks"]["changes"]) == 239 and len(v["checks"]["bright"]) == 238
    if v["stock_jobs"]:
        jobs = v["stock_jobs"]
        assert sum(x["finished"] for x in jobs) == 240 and all(x["spp"] == 64 for x in jobs)
        assert [(x["source"], j, x["first"] + j) for x in jobs for j in range(x["finished"])] == [
            (a["file"], a["index"], a["frame"]) for a in rows
        ]
    return not v["checks"]["veto"] and len(set(x["sha"] for x in rows)) == 240


def audit(k):
    label = k.removesuffix("-proposal")
    a = read(label + "-64")
    b = read(label)
    m = read(label + "-lock")
    q.check_lock(m)
    assert a["wall"] + b["wall"] + read(label + "-ref256")["wall"] <= m["wall"] + 0.05
    ok = validate_receipts(label + "-64", a["native"])
    raw = "-proposal" in k
    ring = raw or b["route"] == "ring"
    test = b["proposal"] if ring else b["native"]
    if ring:
        rows = [a for h in test["groups"] for a in h["frames"]]
        assert [
            (f"pass{j}.rgba", i, x["first"] + i)
            for j, x in enumerate(b["attempts"])
            for i in range(x["finished"])
        ] == [(x["file"], x["index"], x["frame"]) for x in rows]
        assert not b["attempts"][-1]["code"]
        assert raw or not b["veto"]
    else:
        assert b["veto"]
    ok = validate_receipts(k, test) and ok
    duration = b["decision_s"] if raw else b["wall"]
    base = a["wall"] - a["discount"]
    ident = sum(x["sha"] == y["sha"] for x, y in zip(a["native"]["groups"], test["groups"], strict=True))
    return dict(
        scene=k,
        route="ring" if ring else "stock",
        diagnostic=raw,
        identical_groups=ident,
        base=base,
        base_wall=a["wall"],
        wall=duration,
        speed=base / duration,
        both=a["wall"] / duration,
        retries=sum(len(j["retries"]) + int(bool(j["code"])) for j in b["attempts"])
        + sum(bool(j["code"]) for j in test["stock_jobs"]),
        continuous=ok,
    )


def reference(k, verify):
    label = k.removesuffix("-proposal")
    imgs = q.reference_reader(label, verify or k != label)
    assert read(label + "-ref256")["hashes"] == {
        f"{int(a['frame']):03}.png": a["sha256"] for a in q.table(p / (label + "-references.csv"))
    }
    return imgs


def execute(verify):
    frozen = read("freeze")
    for name, h in frozen["source"].items():
        if name in ("gpu_guard.py", "locknotify.py", "grade11.py"):
            blob = subprocess.check_output(
                ["git", "show", "c97dcf7:reports/video-10x/round11/" + name], cwd=p
            )
            assert h == hashlib.sha256(blob).hexdigest(), name
        else:
            assert h == defsha(p / name), name
    intervals = sorted((read(k + "-lock") for k in keys), key=lambda x: x["begin"])
    assert all(a["end"] <= b["begin"] for a, b in zip(intervals, intervals[1:]))
    g.audit = audit
    g.references = reference
    for k in keys:
        g.score(k, verify)
        if (p / (k + "-proposal.mp4")).is_file():
            g.score(k + "-proposal", verify)


if __name__ == "__main__":
    execute("--verify" in sys.argv)
