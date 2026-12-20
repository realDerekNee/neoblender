"""Offline verification on decoded 240-frame films. Use R9 tests and R12 baselines verbatim."""

import sys
from pathlib import Path
import json
import counts13

p = Path(__file__).resolve().parent
t = p.parent / "round12"
r = p.parents[2] / ".experiment/r13"
sys.path.insert(0, str(t))
import score12 as s  # noqa: E402

g = s.g
q = s.prior.q
g.p = p
g.r = r


def read(path):
    return json.loads(path.read_text())


def reference(label, verify):
    k = label.split("-")[0]
    folder = p if k == "cloister" else t
    data = read(folder / (k + "-ref256.json"))
    if k == "cloister":
        assert data["previous"] == read(t / "cloister-partial-references.json")["hashes"]
        assert all(data["hashes"][n] == h for n, h in data["previous"].items())
        q.check_lock(data["lock"])
        assert data["lock"]["wall"] < 240
        assert data["exe"] == read(t / "freeze.json")["renderer"]
        assert sorted(int(n[:3]) for n in data["hashes"]) == sorted(g.ids)
        assert sum(row["finished"] for row in data["jobs"]) == 12
    try:
        g.p = folder
        truth = q.reference_reader(k, verify or label != k)
        assert data["hashes"] == {
            f"{int(x['frame']):03}.png": x["sha256"] for x in q.table(folder / (k + "-references.csv"))
        }
        return truth
    finally:
        g.p = p


def frames(path):
    name = path.stem
    if name.endswith("-64"):
        path = t / (name.split("-")[0] + "-64.mp4")
    elif name == "cloister":
        path = t / path.name
    yield from q.frames(path)


def audit(name):
    k = name.split("-")[0]
    a = read(t / (k + "-64.json"))
    old = s.delivery(k, a, read(t / (k + ".json")))
    if k == name:
        return old
    assert s.prior.validate_receipts(k + "-64", a["native"])
    c = read(p / (name + ".json"))
    assert c["tag"] == name and c["scene"] == k and c["sha"] == q.sha(p / (name + ".mp4"))
    for m in c["locks"]:
        q.check_lock(m)
        assert (
            m["wall"] < 240
            and m["begin"] >= m["handoff"]["ready"] >= m["handoff"]["previous_release_or_receipt"] + 30
        )
    assert abs(sum(m["wall"] for m in c["locks"]) + c["finish"] - c["wall"]) < 1e-5
    tests = [x for group in c["groups"] for x in group["frames"]]
    assert len(c["groups"]) == 12 and len(tests) == 240
    jobs = [j for j in c["jobs"] if j["finished"]]
    assert [(x["source"], i, x["first"] + i) for x in jobs for i in range(x["finished"])] == [
        (x["file"], x["index"], x["frame"]) for x in tests
    ]
    assert [x["frame"] for x in tests] == list(range(240))
    assert len(c["checks"]["changes"]) == 239 and len(c["checks"]["bright"]) == 238
    assert all(
        j["result"]["frames"] == j["finished"] == 20 and j["result"]["spp"] == c["request"] for j in jobs
    )
    assert sum(j["seconds"] for j in c["jobs"]) < c["wall"]
    pixels = 1920 * 1080 * 240
    counts_ok = True
    if c["route"].startswith(("b", "u")):
        cfg = "denoise" if c["route"].startswith("b") else "flat"
        assert c["exe"] == read(p / (cfg + "-build.json"))["exe"] and c["request"] in [16, 8]
        for j in jobs:
            check = counts13.check(j["counters"], j["result"])
            assert j["verified"] == check and j["paths"] == check["total"]
            counts_ok = counts_ok and check["matched"]
            if cfg == "flat":
                counts_ok = counts_ok and check["total"] == 1920 * 1080 * 20 * c["request"]
    else:
        cert = read(p / "equivalence.json")
        exe = cert["exe"]
        if c["route"] == "stack":
            exe = read(p / "hybrid-build.json")["exe"]
            assert all(len(j["filter"]) == 20 and sum(j["filter"]) > 0 for j in jobs)
            a_receipt = read(p / (k + "-a.json"))
            assert [j["local"] for j in jobs] == [j["local"] for j in a_receipt["jobs"] if j["finished"]]
        assert (
            cert["eligible"][k] and c["exe"] == exe and c["env"]["NB_ANIM_PACKET_PROGRAM"] == cert["mode"]
        )
        assert c["request"] == 64
        for j in jobs:
            assert (
                len(j["local"]) == 20
                and len(j["program"]) == 20
                and j["paths"] == sum(row[0] for row in j["local"])
            )
            assert j["local"][0][1] == 0
            assert all(row[1] > 0 for row in j["local"][1:])
            if k == "cone":
                assert all(row[2] > 0 for row in j["local"][1:])
            for paths, used, guard, prefix in j["local"]:
                assert paths == 1920 * 1080 * 64 - used * (64 - prefix) and used + guard <= 1920 * 1080
                assert prefix == int(c["env"]["NB_ANIM_STABLE_SPP"])
    paths = sum(j["paths"] for j in jobs)
    return dict(
        scene=k,
        route=c["route"],
        base=old["base"],
        base_wall=a["wall"],
        wall=c["wall"],
        speed=old["base"] / c["wall"],
        both=a["wall"] / c["wall"],
        paths=paths,
        counts_ok=counts_ok,
        avg_spp=paths / pixels,
        path_ratio=pixels * 64 / paths,
        render=sum(j["seconds"] for j in c["jobs"]),
        wait=sum(m["wait"] for m in c["locks"]),
        retries=sum(len(j["retries"]) + int(not j["finished"]) for j in c["jobs"]),
        continuous=counts_ok
        and not c["checks"]["veto"]
        and not c["repeats"]
        and len(set(x["sha"] for x in tests)) == 240,
    )


def main():
    g.audit = audit
    g.frames = frames
    g.references = reference
    names = [x for x in sys.argv[1:] if x != "--verify"]
    if not names:
        names = ["cloister"] + [
            f.stem
            for f in sorted(p.glob("*.json"))
            if f.stem.split("-")[-1] in ("a", "b8", "b16", "stack", "u16", "u8")
        ]
    for key in names:
        g.score(key, "--verify" in sys.argv)


if __name__ == "__main__":
    main()
