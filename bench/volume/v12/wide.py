"""Measure per-term limits and verify the larger contiguous body window."""

from run12 import *
from routes import native, cycles, matrix, save, contrast, PARTS, out
from intervals import load, welch
from measure import body
from collections import defaultdict
import numpy as np


def experiment():
    jobs = [[36, *body, 256, s, refs / f"wide-{s}.npz"] for s in [240713 + i * 1483 for i in range(6)]]
    tiny = [[36, f"n-{s}", 1024, s, 806, 717, 12, 12] for s in [61001 + 1031 * i for i in range(32)]]
    with ticket("wide", 150) as run:
        tc = launch(run, "amounts", tiny, build="amounts", NB_BRANCH_LEDGER=1)
        reference("wide", jobs, runner=run)
        for i in range(3):
            s = 310087 + i * 1327
            launch(run, "wide" + str(i), [[36, f"n-{s}", 256, s, *body]], build="amounts", NB_BRANCH_LEDGER=1)
    for f in tc.glob("*.glass.aov"):
        assert sha(f) == sha(root / "clean-stock" / f.name)


def summarize():
    a = []
    all_events = []
    lamps = []
    patterns = []
    for j, d in enumerate([root / "amounts"] + [root / f"wide{i}" for i in range(3)]):
        if j > 0:
            r, e = native(d, "cpu", (body[3], body[2]))
            a += r
            all_events += e
        for f in sorted(d.glob("n-*.events.csv")):
            seed = int(f.name.split(".")[0].split("-")[1])
            reg = "tiny" if not j else "body"
            by = defaultdict(lambda: np.zeros(4))
            lamp = defaultdict(lambda: np.zeros(4))
            for row in load(f):
                idx = int(row["branch"])
                charge = np.array([float(row[k]) for k in ("R", "uncapped_R", "clipped", "n")])
                event = row["event"]
                cat = "direct-phase" if event == "in_scatter" else event
                by[PARTS[idx], cat] += charge
                by[PARTS[idx], "total"] += charge
                by["all", cat] += charge
                by["all", "total"] += charge
                if event == "in_scatter":
                    lamp[PARTS[idx], row["light"], row["zone"], int(row["volumes"])] += charge
            for (branch, k), v in by.items():
                patterns.append(
                    dict(
                        region=reg,
                        seed=seed,
                        branch=branch,
                        event=k,
                        R=v[0],
                        without_limits=v[1],
                        loss=v[1] - v[0],
                        clipped=int(v[2]),
                        terms=int(v[3]),
                    )
                )
            for (branch, light, zone, scat), v in lamp.items():
                lamps.append(
                    dict(
                        region=reg,
                        seed=seed,
                        branch=branch,
                        light=light,
                        zone=zone,
                        scat=scat,
                        R=v[0],
                        loss=v[1] - v[0],
                        clipped=int(v[2]),
                        terms=int(v[3]),
                    )
                )
    a += cycles(sorted(refs.glob("wide-*.npz")), "cycles")
    b = matrix(a, "cpu")
    c = matrix(a, "cycles")
    assert b.shape == (3, 4) and c.shape == (6, 4)
    save(out / "wide-ci.csv", contrast(b, c, "body256"))
    save(out / "wide-seeds.csv", a)
    save(out / "wide-ledger.csv", all_events)
    save(out / "cap-rows.csv", patterns)
    save(out / "phase-lamps.csv", lamps)
    summary = []
    for reg in ("tiny", "body"):
        for branch in PARTS:
            for ev in ["lamp", "surface", "direct-phase", "total"]:
                data = [d for d in patterns if (d["region"], d["branch"], d["event"]) == (reg, branch, ev)]
                vals = [d["loss"] for d in data]
                if len(vals) > 1:
                    summary.append(
                        dict(
                            region=reg,
                            branch=branch,
                            event=ev,
                            n=len(vals),
                            R=np.mean([d["R"] for d in data]),
                            **welch(vals),
                        )
                    )
    save(out / "cap-ci.csv", summary)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        experiment()
    summarize()
