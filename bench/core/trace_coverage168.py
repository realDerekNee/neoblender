"""Keep unsigned observations and old controls visible, ineligible and separate."""

import sys
from pathlib import Path
from statistics import median

from physics_r2_report import read
from trace_pair162 import SCENE, folder, g, glass, load, pm
from trace_score161 import save
from trace_suite164 import tables


def product(d, p, k, fresh):
    if fresh:
        prefix = d / "ticket4"
        base = Path(load(prefix / "shared.json")["owner"])
        assert load(prefix / k / "complete.json")["pairs"] == 6
        assert (
            base.parent == d.parent / "round164" or base == d / "product_only"
        ) and (base / "done.json").exists()
        stamp = load(base / "lease.json")
        flag = "measured"
    else:
        prefix = d
        stamp = load(d / "ticket3/rejected.json")
        assert stamp["eligible"] is False and stamp["code"] == 76
        flag = "rejected"
    assert 0 < stamp["seconds"] < 600
    for num, b in enumerate(p["blocks"]):
        if b[0]["scene"] != k:
            continue
        for r in b:
            assert r["scene"] == k and k in g.PRODUCTS
            f = folder(prefix, r)
            rec = load(f / "checked.json")
            assert (
                rec["lease"] == ("ticket4" if fresh else "ticket3")
                and rec["order"] == num
            )
            assert (f / "checked.json").stat().st_mtime_ns <= stamp["end_ns"]
            j = r["job"]
            resp = load(f / "receipt.json")
            a = load(f / "actual.json")
            assert (
                a["seed"] == j["seed"]
                and a["spp"] == j["spp"]
                and a["device"] == "metal"
            )
            assert (
                resp["input"] == j["input"] and resp["sha"] == p["build"]["executable"]
            )
            assert all(resp["flags"][key] == v for key, v in j["flags"].items())
            img = f / a["film"]
            raw = img.with_suffix(".raw")
            assert (
                a["hash"] == pm.digest(img)
                and len(a["ms"]) == 3
                and len(a["limits"]) == 4
            )
            assert all(not sum(map(int, v)) for v in a["limits"])
            yield {
                "scene": k,
                "pair": r["pair"],
                "seed": j["seed"],
                "arm": "AB"[r["arm"]],
                "order": "".join("AB"[z["arm"]] for z in b),
                "owner": stamp["holder"],
                "cap": a["spp"],
                "ms": median(a["ms"]),
                "trace": median(a["trace"]),
                "den": median(a["den"]),
                "handoff": 0,
                "drift": a["drift"],
                "file": str(img),
                "sha": a["hash"],
                "raw": pm.digest(raw) if raw.exists() else "",
                "source": flag,
            }


def archive(root, k):
    d = root / "round160"
    rows = [
        v
        for v in read(d / "cases.csv")
        if v["scene"] == k and v["mode"] in ("base", "both")
    ]
    snap = load(d / "batch.json")
    jobs = [
        r for r in snap["jobs"] if r["scene"] == k and r["variant"] in ("base", "both")
    ]
    assert [r["mode"] for r in rows] == [j["variant"] for j in jobs] == ["base", "both"]
    assert jobs[0]["input"] == jobs[1]["input"]
    owner = load(d / "lease.json")["holder"]
    for i, (row, j) in enumerate(zip(rows, jobs, strict=True)):
        f = d / k / j["job"]["tag"]
        img = Path(row["path"])
        assert pm.digest(img) == row["sha"]
        for key in ("SOBOL4", "REFLECT_SUPPORT"):
            assert j["flags"]["NB_CORE_" + key] == str(i)
        a = load(f / "actual.json")
        assert (
            a["linear"] == row["sha"]
            and a["device"] == "metal"
            and j["job"]["spp"] == 32
        )
        assert (
            int(row["seed"]) == j["job"]["seed"]
            and a["seeds"] == [int(row["seed"])] * 5
        )
        assert row["display_changed"] == "0" and median(a["ms"][1:4]) == float(
            row["ms"]
        )
        assert pm.digest(img.with_suffix(".raw")) == row["raw"]
        yield {
            "scene": k,
            "pair": 0,
            "seed": int(row["seed"]),
            "arm": "AB"[i],
            "order": "AB",
            "owner": owner,
            "cap": 32,
            "ms": float(row["ms"]),
            "trace": float(row["trace"]),
            "den": float(row["den"]),
            "handoff": 0,
            "drift": "",
            "file": str(img),
            "sha": row["sha"],
            "raw": row["raw"],
            "source": "archive160",
        }


def score(root):
    d = root / "round162"
    p = load(d / "batch.json")
    rec = []
    for k in (SCENE, glass.SCENE):
        fresh = False
        if (d / "ticket4" / k / "complete.json").exists():
            owner = Path(load(d / "ticket4/shared.json")["owner"])
            fresh = (owner / "lease.json").exists()
        rec.extend(product(d, p, k, fresh))
    for k in ("monster", "classroom"):
        rec.extend(archive(root, k))
    assert len(rec) == 28
    tables(root, d, rec, True)
    saved = [v for k in (SCENE, glass.SCENE) for v in product(d, p, k, False)]
    save(d / "rejected_cases.csv", saved)


if __name__ == "__main__":
    score(Path(sys.argv[1]).resolve())
