"""Sealed balanced crossover of fixed glass and native materials, one lease at a time."""

import csv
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
        j = rec["job"] | {"spp": 128, "seed": seed, "tag": f"r162_{tag}"}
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

    blocks = []
    for i in range(3):
        for pos, (k, seed) in enumerate(
            [
                (glass.SCENE, glass.SEEDS[i]),
                (SCENE, SEEDS[i]),
                ("classroom", g.pr.SEEDS[i]),
                ("monster", g.pr.SEEDS[i]),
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
        "blocks": blocks,
        "phone": choose(root),
        "build": load(d / "timed-build.json")
        if (d / "timed-build.json").exists()
        else None,
        "production": picks["adapter"],
    }


def folder(d, r):
    j = r["job"]
    return d / r["scene"] / j.get("tag", j.get("label"))


def main(root, action, ticket):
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
        if time.monotonic() - start > 460:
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
            dump(f / "checked.json", {"lease": ticket, "order": i})
    mb.locked()
    dump(a / "done.json", {"seconds": time.monotonic() - start})
    # Only after the entire crossover and well inside the same FIFO ticket.
    if (
        time.monotonic() - start < 400
        and (root / "round165/batch.json").exists()
        and not (root / "round165/build.log").exists()
    ):
        from trace_cause165 import compute

        compute(root, a, start + 520)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])
