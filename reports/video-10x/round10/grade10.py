"""Offline scoring reuses R9 unchanged. Verified stream order and per-GOP source receipts."""

from pathlib import Path
import json
import subprocess
import sys
from hashlib import sha256

p = Path(__file__).resolve().parent
old = p.parent / "round9"
sys.path.insert(0, str(old))
import grade9 as g  # noqa: E402
from grade9 import frames, table  # noqa: E402,F401

new = ("grove", "flacon", "carom")
reg = ("pavilion", "traffic", "washer")
reference_reader = g.references
g.p = p
g.r = p.parents[2] / ".experiment/r10"


def read(name):
    return json.loads((p / name).read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def references(key, verify):
    if key in reg:
        g.p = old
        try:
            return reference_reader(key, True)
        finally:
            g.p = p
    info = read(key + "-ref256.json")
    assert [x["first"] for x in info] == g.ids[::2]
    result = reference_reader(key, verify)
    matches = {k: v for x in info for k, v in x["hashes"].items()}
    assert matches == {
        f"{int(row['frame']):03}.png": row["sha256"] for row in table(p / (key + "-references.csv"))
    }
    return result


def validate(key, obj, freeze):
    assert obj["stock"] == freeze["stock"]
    assert obj["scene"] == key
    assert obj["sha256"] == sha(p / (obj["tag"] + ".mp4"))
    assert abs(sum(v["wall"] for v in obj["locks"]) - obj["wall"]) < 1e-6
    assert abs(sum(v["wait"] for v in obj["locks"]) - obj["wait"]) < 1e-6
    assert [v["first"] for v in obj["groups"]] == list(range(0, 240, 20))
    hashes = []
    for row in obj["groups"]:
        index = row["first"]
        batch = row["encoded"]["frames"]
        assert [v["frame"] for v in batch] == list(range(index, index + 20))
        hashes.extend(v["sha"] for v in batch)
        if row.get("route", "stock") == "stock":
            jobs = [x for x in row["stock"] if x["file"].startswith("stock-")]
            assert all(x["spp"] == 64 for x in jobs)
            source = [(x["source"], i, x["first"] + i) for x in jobs for i in range(x["finished"])]
            assert source == [(x["file"], x["index"], x["frame"]) for x in batch]
            if "route" in row:
                assert row["veto"]
        else:
            assert row["route"] == "paths" and not row["veto"] and row["ring"]["valid"]
            assert len(row["check"]) == 20 and "sentinel" in row and not row["ring"]["injected"]
            assert [(x["file"], x["index"]) for x in batch] == [
                (f"paths-{index:03}.rgba", i) for i in range(20)
            ]
    return len(set(hashes)) == 240 and obj.get("publishable", True)


def check_lock(m):
    assert m["exclusive"] and m["shlock"] and m["inode"] > 0 and m["end"] > m["begin"]
    assert abs(m["wall"] - (m["end"] - m["begin"])) < 0.02


def ledger():
    locks = []
    for key in new + reg:
        locks.extend(read(key + ".json")["locks"])
        locks.extend(read(key + "-64.json")["locks"])
        if key in new:
            locks.extend(x["meter"] for x in read(key + "-ref256.json"))
    locks.extend(x["meter"] for x in read("recovery.json").values())
    locks.sort(key=lambda v: v["begin"])
    for v in locks:
        check_lock(v)
    assert all(x["end"] <= y["begin"] for x, y in zip(locks, locks[1:]))
    print(len(locks), "exclusive ranges, no overlap", flush=True)


def jobs(x):
    for group in x["groups"]:
        yield from group["stock"]
        for k in ("ring", "challenge", "probe"):
            if k in group:
                yield group[k]


def audit(key):
    a, b = read(key + "-64.json"), read(key + ".json")
    freeze = read("freeze.json")
    for name, val in freeze["sources"].items():
        if name in ("bench.py", "grade10.py"):
            blob = subprocess.check_output(
                ["git", "show", freeze["commit"] + ":reports/video-10x/round10/" + name], cwd=p
            )
            assert sha256(blob).hexdigest() == val, name
        else:
            assert sha(p / name) == val, name
    assert b["binary"] == freeze["binary"]
    assert (
        a["inputs"]
        == b["inputs"]
        == json.loads(((old if key in reg else p) / "inputs.json").read_text())[key]["inputs"]
    )
    checks = [validate(key, x, freeze) for x in (a, b)]
    if key in new:
        assert min(x["begin"] for obj in (a, b) for x in obj["locks"]) > freeze["at"]
    lost = sum(max(0, x["seconds"] - x.get("confirmed_s", 0)) for x in jobs(a) if x["code"])
    base = a["wall"] - lost
    num = sum(x["route"] == "stock" for x in b["groups"])
    same = sum(
        x["encoded"]["sha"] == y["encoded"]["sha"] for x, y in zip(a["groups"], b["groups"], strict=True)
    )
    return dict(
        scene=key,
        blind=key in new,
        stock_groups=num,
        path_groups=12 - num,
        identical_groups=same,
        base=base,
        wall=b["wall"],
        speed=base / b["wall"],
        base_wall=a["wall"],
        both=a["wall"] / b["wall"],
        base_wait=a["wait"],
        wait=b["wait"],
        base_failed=sum(bool(x["code"]) for x in jobs(a)),
        failed=sum(bool(x["code"]) for x in jobs(b)),
        replayed=sum(len(x.get("recovered", [])) for x in jobs(b)),
        continuous=all(checks),
    )


if __name__ == "__main__":
    g.references = references
    g.audit = audit
    keys = [k for k in sys.argv[1:] if k in new + reg]
    if not keys:
        ledger()
    for key in keys or new + reg:
        g.score(key, "--verify" in sys.argv)
