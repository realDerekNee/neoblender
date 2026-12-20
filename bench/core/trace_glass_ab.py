"""Interleave exactly the two measured glass releases in one Metal lease."""

import sys
from pathlib import Path
from statistics import median

import metal_batch as mb
import product_metal as pm
from paired_pacing import save
from product_linear import load
from trace_breakdown import dump, execute
from trace_heat import layers
from trace_stable import validate

SEEDS = (1877, 7937, 16381)
SCENE = "perfume_glass"


def plan(root):
    jobs = []
    for i, s in enumerate((*SEEDS, *reversed(SEEDS))):
        source = []
        for ver, n, mode in [("R7", 128, "refT32"), ("R8", 140, "refControl")]:
            d = root / f"round{n}"
            b = load(d / "batch.json")
            run = next(j for j in b["jobs"] if j["mode"] == f"{mode}_{s}")
            ref = load(d / SCENE / run["mode"] / "plan.json")
            assert ref["sha256"] == b["sha"] == pm.digest(Path(run["program"]))
            assert ref["input"] == pm.digest(pm.work / "scenes" / f"{SCENE}.nb")
            assert ref["flags"] == {
                **pm.common,
                "DENOISE": "0",
                "SEED": str(s),
                **run["settings"],
            }
            source.append(
                {
                    "run": run | {"mode": f"ref{ver}_{i}_{s}"},
                    "version": ver,
                    "round": n,
                    "step": i,
                    "snapshot": b["snapshot"],
                    "sha": b["sha"],
                    "expected": pm.digest(d / SCENE / run["mode"] / "linear.f32"),
                }
            )
        assert source[0]["expected"] == source[1]["expected"]
        assert all(
            source[0]["run"][k] == source[1]["run"][k]
            for k in run
            if k not in ["mode", "program"]
        )
        jobs.extend(reversed(source) if i % 2 else source)
    return jobs


def score(d, groups=6):
    variants = 5 if d.name == "round151" else 2
    rows = []
    costs = []
    for i, j in enumerate(load(d / "batch.json")[: groups * variants]):
        mode = j["run"]["mode"]
        p = d / SCENE / mode
        log = (p / "gpu.log").read_text()
        r = load(p / "actual.json")
        assert not r["drift"] and not any(r["limits"])
        validate(j["run"], log)
        assert load(p / "plan.json")["sha256"] == j["sha"]
        h = pm.digest(p / "linear.f32")
        row = {
            "step": j["step"],
            "slot": i % variants,
            "version": j["version"],
            "seed": r["seed"],
        }
        frames = log.split("hb: metal wf")[2:]
        group = []
        for idx, (f, ms, tr, den) in enumerate(
            zip(frames, r["ms"], r["trace"], r["den"], strict=True), 1
        ):
            group.append(
                {
                    **row,
                    "index": idx,
                    "ms": ms,
                    "trace": tr,
                    "den": den,
                    "other": ms - tr - den,
                    **layers(f),
                }
            )
        rows += group
        costs.append(
            {
                **row,
                **{
                    k: median(x[k] for x in group)
                    for k in [
                        "ms",
                        "trace",
                        "den",
                        "other",
                        "gpu",
                        "idle",
                        "encode",
                        "commit",
                        "wait_less_gpu",
                        "commands",
                        "gaps",
                    ]
                },
                "hash": h,
                "historic_match": h == j["expected"],
            }
        )
    assert len(rows) == 3 * groups * variants
    save(d / "hot.csv", rows)
    save(d / "paired.csv", costs)
    if variants == 5:
        assert all(k["historic_match"] for k in costs)
        for key in dict.fromkeys(k["version"] for k in costs):
            group = [k for k in costs if k["version"] == key]
            print(
                key,
                *[
                    round(sum(q[f] for q in group) / len(group), 2)
                    for f in ("ms", "trace", "gpu", "idle", "encode", "commit", "den")
                ],
            )
        return
    for i in range(6):
        a, b = sorted(costs[i * 2 : i * 2 + 2], key=lambda x: x["version"])
        print(
            a["seed"],
            a["slot"],
            *[round(z["ms"], 2) for z in [a, b]],
            a["hash"] == b["hash"],
        )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round146"
    action = sys.argv[2]
    if action == "run":
        assert not (d / "batch.json").exists() and (d / "PLAN.md").exists()
        dump(d / "batch.json", plan(root))
        mb.quiet.MAX_JOB_SECONDS = 240
        mb.batch(d, str(root), "worker")
        score(d)
    elif action == "worker":
        mb.locked()
        jobs = plan(root)
        assert jobs == load(d / "batch.json")
        for j in jobs:
            run = j["run"]
            print(run["mode"], flush=True)
            r = execute(d, **(run | {"program": Path(run["program"])}))
            assert not r["drift"] and not any(r["limits"])
            validate(run, (d / SCENE / run["mode"] / "gpu.log").read_text())
    elif action == "score":
        score(d)
