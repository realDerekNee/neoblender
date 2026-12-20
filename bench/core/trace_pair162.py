"""Sealed balanced crossover of fixed glass and native materials, one lease at a time."""

import csv
import re
import shutil
import sys
import time
from pathlib import Path

import metal_batch as mb
import trace_bounce_grid as grid
import trace_general as g
import trace_glass_ab as glass
from trace_common161 import pool, reconstruct
from trace_port161 import CAPS, SCENE, SEEDS, capture, dump, load, pm, run_one

EXE = pm.work / "timed-160/timed_bench"


def choose(root):
    src = root / "round161/exact.csv"
    if src.is_file():
        with src.open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["speed"] and r["tag"].startswith("timed-")
            ]
        if rows:
            return min(rows, key=lambda r: float(r["ms"]))["tag"][6:]
    return "fast"


def plan(root):
    d = root / "round162"
    picks = load(root / "round160/batch.json")
    assert picks["adapter"] == pm.digest(grid.EXE)
    cap, t = CAPS[choose(root)]

    def product(k, seed):
        if k == SCENE:
            a = load(root / "round156/phone_dark/refOld_16319/plan.json")
            flags = a["flags"] | {"NB_ADAPTIVE": t}
            spp = cap
        else:
            a = load(root / f"round159/{k}/refnested_{seed}/plan.json")
            flags = a["flags"]
            assert tuple(
                flags["NB_CORE_GLASS_" + suffix]
                for suffix in ("STRATA", "DETAIL", "WALK")
            ) == ("nested", "1", "4")
            spp = 96
        src = pm.work / f"scenes/{k}.nb"
        assert pm.digest(src) == a["input"]
        return {
            "seed": seed,
            "spp": spp,
            "input": a["input"],
            "program": str(EXE),
            "source": str(src),
            "flags": flags | {"SEED": str(seed)},
        }

    def make(k, seed, pair, arm):
        flags = {"NB_CORE_SOBOL4": str(arm), "NB_CORE_REFLECT_SUPPORT": str(arm)}
        tag = f"p{pair}{'B' if arm else 'A'}_{seed}"
        if k in g.PRODUCTS:
            j = product(k, seed)
            return {
                "scene": k,
                "pair": pair,
                "arm": arm,
                "job": j | {"label": tag, "flags": j["flags"] | flags},
            }
        rec = next(
            r for r in picks["jobs"] if r["scene"] == k and r["variant"] == "base"
        )
        j = rec["job"] | {"spp": 128, "seed": seed, "tag": f"safe162_{tag}"}
        flags.update(NB_CORE_PACED="1", NB_CORE_BANDS="bounded")
        assert j["runs"] == 5 and rec["input"] == pm.digest(
            Path(j["out"]) / "scene.json"
        )
        return rec | {
            "pair": pair,
            "arm": arm,
            "variant": "both" if arm else "base",
            "flags": rec["flags"] | flags,
            "job": j,
        }

    production_seeds = (4523, 13297, 31687)
    blocks = []
    for i in range(3):
        for pos, (k, seed) in enumerate(
            [
                (glass.SCENE, glass.SEEDS[i]),
                (SCENE, SEEDS[i]),
                ("classroom", production_seeds[i]),
                ("monster", production_seeds[i]),
            ]
        ):
            blocks.append(
                [
                    make(k, seed, i, arm)
                    for arm in ((0, 1) if (i + pos) % 2 == 0 else (1, 0))
                ]
            )
    for i in reversed(range(3)):
        blocks.append(
            [
                make(glass.SCENE, glass.SEEDS[i], i + 3, arm)
                for arm in ((1, 0) if i % 2 == 0 else (0, 1))
            ]
        )
    for i in reversed(range(3)):
        blocks.append(
            [
                make(SCENE, SEEDS[i], i + 3, arm)
                for arm in ((0, 1) if i % 2 == 0 else (1, 0))
            ]
        )
    return {
        "blocks": sorted(blocks, key=lambda b: b[0]["scene"] not in g.PRODUCTS),
        "phone": choose(root),
        "build": load(d / "timed-build.json")
        if (d / "timed-build.json").exists()
        else None,
        "production": picks["adapter"],
    }


def folder(d, r):
    j = r["job"]
    return d / r["scene"] / j.get("tag", j.get("label"))


def product_only(root, t, deadline):
    """An interrupted reader must never be called through a resume path."""
    mb.locked()
    d = root / "round162"
    a = d / "ticket4"
    if (
        a.exists()
        or deadline - time.monotonic() < 181
        or shutil.disk_usage(d).free < 2 * 2**30
    ):
        return
    plan0 = load(d / "batch.json")
    assert plan0 == plan(root)
    assert pm.digest(EXE) == plan0["build"]["executable"]
    a.mkdir()
    dump(a / "shared.json", {"owner": str(t)})
    for k, reserve in ((glass.SCENE, 46), (SCENE, 14)):
        blocks = [(i, b) for i, b in enumerate(plan0["blocks"]) if b[0]["scene"] == k]
        assert len(blocks) == 6 and k in g.PRODUCTS
        for i, b in blocks:
            if deadline - time.monotonic() < reserve:
                dump(a / "budget.json", {"skipped": i, "scene": k})
                return
            for r in b:
                assert r["scene"] == k and r["job"]["program"] == str(EXE)
                f = folder(a, r)
                f.parent.mkdir(exist_ok=True)
                out = run_one(f.parent, r["job"])
                log = (f / "gpu.log").read_text()
                assert ("nb: bounce sobol4=1 support=1" in log) == bool(r["arm"])
                assert len(out["limits"]) == 4 and "NB_TIMED_LINEAR 4" in log
                if k == glass.SCENE:
                    assert log.count("nb: glass detail direct=") == 4
                    assert (f / "linear.raw").stat().st_size == 1280 * 720 * 12
                dump(f / "checked.json", {"lease": "ticket4", "order": i})
        mb.locked()
        dump(
            a / k / "complete.json",
            {"pairs": 6, "remaining": deadline - time.monotonic()},
        )


def remainder(root, t, deadline):
    d = root / "round162"
    if (d / "ticket3/rejected.json").exists():
        if (d / "strict-plan.json").exists():
            from trace_reference168 import fill

            fill(root, t, deadline)
        product_only(root, t, deadline)
        return
    if (
        (d / "ticket3/pending.json").is_file()
        and not (d / "ticket4").exists()
        and deadline - time.monotonic() > 126
    ):
        p = plan(root)
        assert load(d / "batch.json") == p
        path = d / "ticket4"
        path.mkdir()
        dump(path / "plan.json", p)
        dump(path / "shared.json", {"owner": str(t)})
        main(root, "worker", "ticket4", deadline)


def main(root, action, ticket, deadline=None):
    d = root / "round162"
    a = d / ticket
    p = plan(root)
    if action == "check":
        return
    if action == "run":
        assert (d / "PLAN.md").exists() and not a.exists()
        a.mkdir()
        if (d / "batch.json").exists():
            assert load(d / "batch.json")["blocks"] == p["blocks"]
        else:
            dump(d / "batch.json", p)
        dump(a / "plan.json", p)
        mb.quiet.MAX_JOB_SECONDS = 540
        mb.batch(a, str(root), "worker", ticket)
        return
    mb.locked()
    assert action == "worker" and load(a / "plan.json") == p
    start = time.monotonic()
    if not p["build"]:
        capture.build(root, 160)
    assert pm.digest(EXE) == load(d / "timed-build.json")["executable"]
    capture.confirm(d / "timed-build.log", pm.work / "timed-160")
    assert pm.digest(EXE) != pm.digest(pm.work / "timed-156/timed_bench")
    if not (d / "common.json").exists():
        reconstruct(root, d, glass.SCENE)
    for k in g.pr.SCENES:
        pool(
            d,
            k,
            [g.pr.LOCAL / k / f"truth_{i}.f32" for i in range(4)],
            (360, g.pr.WIDTH[k], 3),
        )
    for i, block in enumerate(p["blocks"]):
        if all((folder(d, r) / "checked.json").is_file() for r in block):
            continue
        assert all(not folder(d, r).exists() for r in block)
        # Start only whole pairs. Never reuse an interrupted arm.
        cutoff = 460 if block[0]["scene"] in g.PRODUCTS else 411
        if time.monotonic() - start > cutoff or (
            deadline and deadline - time.monotonic() < 115
        ):
            dump(a / "pending.json", {"block": i})
            return
        for r in block:
            k = r["scene"]
            f = folder(d, r)
            if k in g.PRODUCTS:
                f.parent.mkdir(exist_ok=True)
                data = run_one(f.parent, r["job"])
                if data["drift"]:
                    dump(f / "drift.json", {"bytes": data["drift"]})
            else:
                g.run_one(d, r, grid.EXE)
            log = (f / "gpu.log").read_text()
            assert ("nb: bounce sobol4=1 support=1" in log) == bool(r["arm"])
            if k in g.PRODUCTS:
                assert "NB_TIMED_LINEAR 4" in log and len(data["limits"]) == 4
                if k == glass.SCENE:
                    assert (f / "linear.raw").stat().st_size == 1280 * 720 * 12
                    assert log.count("nb: glass detail direct=") == 4
            else:
                spans = re.findall(
                    r"texture bands=(\d+) max_paths=(\d+) max_ms=([.\d]+) compact=(\w+)",
                    log,
                )
                assert len(spans) == 5 and all(
                    0 < int(v[1]) <= 16384 and 0 < float(v[2]) <= 12 for v in spans
                ), "unbounded production grid"
                dump(f / "bounds.json", {"record": spans})
            dump(f / "checked.json", {"lease": ticket, "order": i})
    mb.locked()
    dump(a / "done.json", {"seconds": time.monotonic() - start})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])
