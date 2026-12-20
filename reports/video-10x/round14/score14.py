"""Offline validation of decoded films and per-pixel work. Never imported by the renderer."""

from collections import Counter
import json
from pathlib import Path
import sys

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r14"
sys.path.insert(0, str(p.parent / "round13"))
from score13 import g, q, counts13  # noqa: E402

keys = ("attic", "cone", "cloister")
area = 1920 * 1080
g.p = p
g.r = r


def read(tag):
    return json.loads((p / (tag + ".json")).read_text())


def lock(m):
    q.check_lock(m)
    assert 0 < m["wall"] < m["deadline_s"] == 240
    assert m["begin"] >= m["handoff"]["ready"] >= m["handoff"]["previous_release_or_receipt"] + 30
    assert m["task"].startswith("R14-")


def uniform(jobs, n):
    for a in jobs:
        assert a["spp"] == n
        assert a["verified"][: a["finished"]] == [[area, n]] * a["finished"]
        assert a["code"] or a["finished"] == a["result"]["frames"] == a["count"]


def references(k, verify):
    info = read(k + "-ref256")
    assert info["exe"] == read("base-build")["exe"]
    for m in info["locks"]:
        lock(m)
    uniform(info["jobs"], 256)
    assert [j["first"] + i for j in info["jobs"] for i in range(j["finished"])] == g.ids
    out = q.reference_reader(k, verify or (p / (k + "-references.csv")).exists())
    assert info["hashes"] == {
        f"{int(x['frame']):03}.png": x["sha256"] for x in q.table(p / (k + "-references.csv"))
    }
    return out


def delivery(k, tag):
    a = read(tag)
    assert a["tag"] == tag and a["scene"] == k and a["sha"] == q.sha(p / (tag + ".mp4"))
    for m in a["locks"]:
        lock(m)
    assert abs(sum(m["wall"] for m in a["locks"]) + a["finish"] - a["wall"]) < 1e-5
    assert sum(j["seconds"] for j in a["jobs"]) < a["wall"]
    frames = [x for group in a["groups"] for x in group["frames"]]
    assert len(a["groups"]) == 12 and all(len(group["frames"]) == 20 for group in a["groups"])
    assert [(j["source"], i, j["first"] + i) for j in a["jobs"] for i in range(j["finished"])] == [
        (x["file"], x["index"], x["frame"]) for x in frames
    ]
    assert [x["frame"] for x in frames] == list(range(240))
    assert (
        len(a["checks"]["changes"]) == 239
        and len(a["checks"]["bright"]) == 238
        and len(a["checks"]["borders"]) == 240
    )
    if k != tag:
        assert a["exe"] == read("base-build")["exe"]
        uniform(a["jobs"], 64)
    else:
        assert a["exe"] == read("candidate-build")["exe"]
    return a, not a["checks"]["veto"] and not a["repeats"] and len({f["sha"] for f in frames}) == 240


def audit(k):
    base, c1 = delivery(k, k + "-64")
    trial, c2 = delivery(k, k)
    hist = Counter()
    aux = 0
    valid = True
    for job in trial["jobs"]:
        if not job["finished"]:
            continue
        a = job["result"]
        assert job["finished"] == a["frames"] == a["keys"] == a["motion"] == 20
        check = counts13.check(job["counters"], a)
        assert check == job["verified"] and check["total"] == job["paths"]
        valid = valid and check["matched"]
        for obs in job["counters"]:
            if obs["kind"] == "observed":
                assert obs["width"] == 1920 and obs["height"] == 1080
                hist.update(obs["hist"])
            else:
                assert obs["kind"] == "guide"
                aux += obs["done"]
    pixels = area * 240
    assert sum(hist.values()) == pixels
    observed = sum(int(s) * n for s, n in hist.items())
    total = observed + aux
    assert sum(j["paths"] for j in trial["jobs"] if j["finished"]) == total
    return dict(
        scene=k,
        base=base["wall"],
        wall=trial["wall"],
        speed=base["wall"] / trial["wall"],
        base_render=sum(j["seconds"] for j in base["jobs"]),
        render=sum(j["seconds"] for j in trial["jobs"]),
        base_retries=sum(len(j["retries"]) + int(bool(j["code"])) for j in base["jobs"]),
        retries=sum(not j["finished"] for j in trial["jobs"]),
        valid_paths=total,
        observed=observed,
        guide=aux,
        geometry_queries=pixels,
        avg_spp=total / pixels,
        path_ratio=64 * pixels / total,
        counts_ok=valid,
        continuous=c1 and c2 and valid,
        distribution=" ".join(f"{n}={hist[n]}" for n in sorted(hist, key=int)),
    )


def ledger(verify):
    logs = [read("physics/lease")]
    for k in keys:
        for suffix in ("-ref256", "-64", ""):
            logs.extend(read(k + suffix)["locks"])
    for x in sorted(p.glob("pilot*-tests.json")):
        logs.append(read(x.stem)["lock"])
    logs.sort(key=lambda x: x["begin"])
    for m in logs:
        lock(m)
    assert all(x["end"] + 30 <= y["begin"] for x, y in zip(logs, logs[1:]))
    g.store(
        "locks.csv",
        [{k: m[k] for k in ("task", "begin", "end", "wall", "wait", "deadline_s", "inode")} for m in logs],
        verify,
    )
    print(len(logs), "tickets, longest", max(m["wall"] for m in logs), "s")


if __name__ == "__main__":
    g.audit = audit
    g.references = references
    verify = "--verify" in sys.argv
    cases = [x for x in sys.argv[1:] if x in keys] or keys
    for k in cases:
        if "--truth" in sys.argv:
            print(k, len(references(k, verify)))
        else:
            g.score(k, verify)
    if "--truth" not in sys.argv and tuple(cases) == keys:
        ledger(verify)
