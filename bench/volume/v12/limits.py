"""No writes to the source scene. Compare actual original and uncapped
paths using paired seeds within each engine, then independent Welch intervals."""

from run12 import *
from controls import batch
from routes import native, cycles, matrix, paired, contrast, save, out
from intervals import PARTS, load
from measure import body
import numpy as np


def run_limits(resume=False):
    cfg = json.loads(rna.read_text())
    cfg["cycles"]["sample_clamp_indirect"] = 0
    no_cap = root / "limit.json"
    no_cap.write_text(json.dumps(cfg))
    with ticket("limits-resume" if resume else "limits", 145) as r:
        if resume:
            assert len(list(refs.glob("muted-*.npz"))) == 16
            assert (root / "log/cy-muted.out").read_text().count("MUTED p108 0.0") == 16
        else:
            batch("muted", r)
        rows = [[36, f"n-{s}", 1024, s, 806, 717, 12, 12] for s in (61001 + 1031 * i for i in range(32))]
        launch(r, "uncapped", rows, build="amounts", NB_BRANCH_LEDGER=1, NB_PROBE_CYCLES_JSON=no_cap)
        jobs = [
            [36, 796, 707, 32, 32, 1024, s, refs / f"unlimited-{s}.npz"]
            for s in (141211 + 1193 * i for i in range(32))
        ]
        reference("cy-unlimited", jobs, control="unlimited", runner=r)
        jobs = [
            [36, *body, 256, s, refs / f"bodyfree-{s}.npz"] for s in (240713 + i * 1483 for i in range(6))
        ]
        reference("cy-bodyfree", jobs, control="unlimited", runner=r)
        jobs = [
            [36, 796, 707, 32, 32, 1024, s, refs / f"groups-{s}.npz"]
            for s in (141211 + 1193 * i for i in range(32))
        ]
        reference("cy-groups", jobs, control="groups", runner=r)
        jobs = [
            [36, *body, 256, s, refs / f"widegroups-{s}.npz"] for s in (240713 + i * 1483 for i in range(6))
        ]
        reference("cy-widegroups", jobs, control="groups", runner=r)


def score():
    rows = []
    eff = []
    summary = []
    for size, source, trial, region, count in [
        ("tiny", "fresh", "unlimited", np.s_[10:22, 10:22], 32),
        ("body", "wide", "bodyfree", None, 6),
    ]:
        a = cycles(sorted(refs.glob(source + "-*.npz")), source, region) + cycles(
            sorted(refs.glob(trial + "-*.npz")), trial, region
        )
        c0, c1 = matrix(a, source), matrix(a, trial)
        assert len(c0) == len(c1) == count
        if size == "tiny":
            b0 = matrix(native(root / "amounts", "a")[0], "a")
            b1 = matrix(native(root / "uncapped", "b")[0], "b")
        for i, key in enumerate(["R", "without_limits"]):
            dat = [z for z in load(out / "cap-rows.csv") if z["region"] == size and z["event"] == "total"]
            seeds = sorted({int(v["seed"]) for v in dat})
            m = {(int(z["seed"]), z["branch"]): float(z[key]) for z in dat}
            nn = np.array([[m[s, p] for p in PARTS] for s in seeds])
            if size == "tiny":
                print(key, np.max(np.abs(nn - [b0, b1][i])))
                if i == 0:
                    assert np.allclose(nn, b0, atol=2e-6)
                else:
                    # A real rerun changes subsequent camera proposals. Record that
                    # secondary effect separately from replay on the original paths.
                    eff += paired(b1 - nn, "unlimited_rerun_minus_replay")
                    summary += contrast(nn, c1, "tiny_replay")
                    for s, val in zip(seeds, nn):
                        rows.append(
                            dict(size=size, engine="neo", key="replay", seed=s, **dict(zip(PARTS, val)))
                        )
                    nn = b1
            elif i == 0:
                b0 = nn
            else:
                b1 = nn
            for engine, vals, ss in [
                ("neo", nn, seeds),
                (
                    "cycles",
                    [c0, c1][i],
                    sorted([z["seed"] for z in a if z["arm"] == [source, trial][i] and z["branch"] == "all"]),
                ),
            ]:
                assert len(vals) == len(ss)
                for s, val in zip(ss, vals):
                    rows.append(dict(size=size, engine=engine, key=key, seed=s, **dict(zip(PARTS, val))))
        for tag, z, t in [("capped", b0, c0), ("unlimited", b1, c1), ("extra", b1 - b0, c1 - c0)]:
            summary += contrast(
                z, t, size + "_" + ("replay" if size == "body" and tag == "unlimited" else tag)
            )
        eff += paired(b1 - b0, size + "_neo")
        eff += paired(c1 - c0, size + "_cycles")
    for name, data in [("ci", summary), ("seeds", rows), ("effects", eff)]:
        save(out / ("limits-" + name + ".csv"), data)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_limits()
    if sys.argv[1] == "resume":
        run_limits(resume=True)
    score()
