"""Prepared-scene adapter. Preserve the sample stream of stochastic material pairs."""

import difflib
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cpu_film as cpu
import trace_general as g
import trace_production_r8 as pr
from product_linear import load
from trace_breakdown import dump
from trace_schedule import swap

BUILD = pm.work / "production-158"
EXE = pr.LOCAL / "production158"
STUDIO = pm.work / "v156/gpu_bench"


def build():
    shutil.copytree(g.BUILD, BUILD)
    src = BUILD / "crates/neoblender-render/src"
    p = src / "metal_pt.metal"
    swap(
        p,
        "            if (rr && !(m.flags & 4u)) {",
        """            // Material sampling precedes roulette on this branch. Moving
            // next1 across the stochastic pair swaps two Sobol dimensions.
            // Sheen orientation also uses the current dimension index.
            bool stochastic_pair = (m.flags & 65536u) && m.color2.w > 0.f &&
                                     c.objinv[uint(m.pa)].w > 0.f;
            bool phase = (m.flags & (64u|256u)) == (64u|256u);
            if (rr && !(m.flags & 4u) && !stochastic_pair && !phase) {""",
    )
    for f in (BUILD / "crates").rglob("*.rs"):
        f.touch()
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("production"), EXE)
    dest = Path("target/single/ordered-rr.patch")
    key = p.relative_to(BUILD)
    dest.write_text(
        "".join(
            difflib.unified_diff(
                (g.BUILD / key).read_text().splitlines(True),
                p.read_text().splitlines(True),
                "a/" + str(key),
                "b/" + str(key),
            )
        )
    )


def plan(root):
    base = g.plan(root)
    rows = []
    for i, rec in enumerate(j for j in base["jobs"] if j["variant"] == "base"):
        k = rec["scene"]
        real = k in pr.SCENES
        for idx, s in enumerate(pr.SEEDS if real else (52121,)):
            for label in ["base", "early"] if (i + idx) % 2 else ["early", "base"]:
                opts = {"NB_CORE_EARLY_RR": str(int(label == "early"))}
                tag = f"ref{label}_{s}"
                j = rec["job"]
                if k in g.PRODUCTS:
                    j = j | {
                        "settings": j["settings"] | opts,
                        "mode": tag,
                        "program": str(STUDIO),
                    }
                else:
                    j = j | {"tag": "r158_" + tag, "spp": 32 if real else 8}
                    opts["CORE_COMPARE_RR"] = "early" if label == "early" else "late"
                rows.append(
                    rec
                    | {
                        "variant": label,
                        "job": j | {"seed": s},
                        "flags": rec["flags"] | opts,
                    }
                )
    return base | {
        "studio": pm.digest(STUDIO),
        "adapter": pm.digest(EXE),
        "seed": None,
        "jobs": rows,
    }


def run(root, action):
    d = root / "round158"
    jobs = plan(root)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", jobs)
        mb.quiet.MAX_JOB_SECONDS = 330
        mb.batch(d, str(root), "worker")
        return
    assert action == "worker" and jobs == load(d / "batch.json")
    mb.locked()
    for rec in jobs["jobs"]:
        g.run_one(d, rec, EXE)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2])
