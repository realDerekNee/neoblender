"""Keep a single bounded queue ticket, checkpoint at job boundaries."""

import sys
import time
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cells as c
import trace_general as g
import trace_strata as glass
from product_linear import load
from trace_breakdown import dump

STUDIO = pm.work / "v156/gpu_bench"
ORDER = [156, 157, 153, 155]


def layout(root):
    d = load(root / "round150/batch.json")
    jobs = []
    for rec in d["jobs"]:
        j = rec["job"]
        tag = "Old" if "Scan" in j["mode"] else "Support"
        opts = {
            "NB_CORE_SCANLINES": "1" if tag == "Old" else "2",
            "NB_CORE_PLANE_EDGE": "5",
        }
        jobs.append(
            rec
            | {
                "scene": j["scene"],
                "variant": tag,
                "job": j
                | {
                    "mode": f"ref{tag}_{j['seed']}",
                    "settings": j["settings"] | opts,
                    "program": str(STUDIO),
                },
            }
        )
    cross = []
    samples = g.plan(root)
    for i, rec in enumerate(x for x in samples["jobs"] if x["variant"] == "base"):
        for label in (
            ["base", "support", "end"] if i % 2 == 0 else ["end", "support", "base"]
        ):
            opts = {
                "NB_CORE_SCANLINES": "2" if label == "support" else "1",
                "NB_CORE_PLANE_EDGE": "5",
            }
            j = rec["job"]
            tag = f"ref{label}_40169"
            if rec["scene"] in g.PRODUCTS:
                j = j | {
                    "settings": j["settings"] | opts,
                    "mode": tag,
                    "program": str(STUDIO),
                }
            else:
                j = j | {"tag": "r156_" + tag}
            cross.append(
                rec
                | {
                    "variant": label,
                    "job": j | {"seed": 40169},
                    "flags": rec["flags"] | opts,
                }
            )
    return samples | {
        "studio": pm.digest(STUDIO),
        "jobs": jobs,
        "cross": cross,
        "seed": 40169,
    }


def higher(root):
    base = g.plan(root)
    jobs = []
    for rec in base["jobs"]:
        if rec["scene"] in g.pr.SCENES and rec["variant"] == "early":
            for s in g.pr.SEEDS:
                j = rec["job"] | {
                    "seed": s,
                    "runs": 3,
                    "spp": 128,
                    "tag": f"r157_early_{s}",
                }
                jobs.append(rec | {"job": j})
    return base | {"jobs": jobs, "seed": list(g.pr.SEEDS)}


def plan(root, n):
    return {156: layout, 157: higher, 153: g.plan, 155: c.plan}[n](root)


def main(root, action):
    records = []
    for n in ORDER:
        d = root / f"round{n}"
        batch = d / "batch.json"
        data = plan(root, n)
        if action == "run":
            assert not batch.exists() and (d / "PLAN.md").exists()
            dump(batch, data)
        else:
            assert data == load(batch)
        for rec in data["jobs"] + data.get("cross", []):
            records.append((d, n, rec))
    # After the invalid camera-glossy flag was identified, put the two
    # compatibility proxies last. Keep per-scene control brackets unchanged.
    if (root / "round153/second/input-fix.json").exists():
        records.sort(key=lambda x: x[2]["scene"] in ("spring", "junk"))
    if action == "check":
        return
    if action in ("run", "continue", "resume", "finish"):
        perfume = root / "round152"
        assert glass.plan(root, 152) == load(perfume / "batch.json")
        if action == "run":
            assert not (perfume / glass.SCENE).exists()
        else:
            assert (perfume / "lease.json").exists()
        receipt = (
            root
            / "round153"
            / {
                "run": "first",
                "continue": "second",
                "resume": "third",
                "finish": "fourth",
            }[action]
        )
        mb.quiet.MAX_JOB_SECONDS = 525
        mb.batch(receipt, str(root), "worker", str(receipt))
        if action == "run":
            dump(perfume / "lease.json", load(receipt / "lease.json"))
        for n in ORDER:
            d = root / f"round{n}"
            receipts = [
                load(q) for q in sorted((root / "round153").glob("*/lease.json"))
            ]
            dump(
                d / "lease.json",
                receipts[0] if len(receipts) == 1 else {"leases": receipts},
            )
        return
    assert action == "worker"
    mb.locked()
    begin = time.monotonic()
    directory = Path(sys.argv[3])
    if directory.name == "first":
        perfume = root / "round152"
        data = glass.plan(root, 152)
        assert data == load(perfume / "batch.json")
        glass.measure(perfume, data)
    invalid = {
        p.parent.name[3:].split("_")[0]
        for p in (root / "round152").glob("*/*/invalid.json")
    }
    quarantined = set()
    for i, (d, n, rec) in enumerate(records):
        j = rec["job"]
        if (
            rec["scene"] == g.PRODUCTS[1]
            and j.get("settings", {}).get("NB_CORE_GLASS_STRATA") in invalid
        ):
            print("quarantined", j["mode"], flush=True)
            continue
        key = j["mode"] if rec["scene"] in g.PRODUCTS else j["tag"]
        p = d / rec["scene"] / key
        keyset = (rec["scene"], tuple(sorted(j.get("settings", {}).items())))
        if (p / "invalid.json").exists():
            quarantined.add(keyset)
        if keyset in quarantined:
            print("quarantined", key, flush=True)
            continue
        if (p / "checked.json").exists():
            assert (p / "actual.json").exists()
            continue
        assert not p.exists(), str(p)
        if time.monotonic() - begin > 473:
            dump(directory / "pending.json", {"remaining": len(records) - i})
            return
        print(f"{n} {i + 1}/{len(records)} {key}", flush=True)
        g.run_one(d, rec, c.EXE if n == 155 else g.EXE)
        if (p / "invalid.json").exists():
            quarantined.add(keyset)
            continue
        if rec["variant"] == "cells":
            assert "packed GGX tables offset=" in (p / "gpu.log").read_text()
        dump(
            p / "checked.json",
            {"ticket": directory.name, "seconds": time.monotonic() - begin, "order": i},
        )
    dump(directory / "finished.json", {"jobs": len(records)})


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
