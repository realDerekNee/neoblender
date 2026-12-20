"""Hold image-space guide support constant even at a screen boundary."""

import metal_batch as mb
import product_metal as pm
import trace_general as g
import trace_strata as glass
from product_linear import load

NEW = pm.work / "v159/gpu_bench"


def plan(root):
    a = glass.plan(root, 152)
    jobs = [
        j | {"program": str(NEW)}
        for j in a["jobs"]
        if j["settings"]["NB_CORE_GLASS_STRATA"] == "nested"
    ]
    assert len(jobs) == 3
    cross = []
    for rec in g.plan(root)["jobs"]:
        if rec["variant"] != "nested":
            continue
        for mode in ["base", "border", "end"]:
            j = rec["job"].copy()
            tag = f"ref{mode}_{g.SEED}"
            if rec["scene"] in g.PRODUCTS:
                j.update(mode=tag, program=str(NEW if mode == "border" else g.STUDIO))
            else:
                j["tag"] = "r159_" + tag
            cross.append(rec | {"job": j, "variant": mode})
    assert len(cross) == 18
    return a | {
        "version": 159,
        "sha": pm.digest(NEW),
        "old": pm.digest(g.STUDIO),
        "source": pm.digest(
            pm.work / "source-v159/crates/neoblender-render/src/metal_pt.metal"
        ),
        "adapter": pm.digest(g.EXE),
        "jobs": jobs,
        "cross": cross,
    }


def run(root):
    mb.locked()
    d = root / "round159"
    data = plan(root)
    assert data == load(d / "batch.json")
    glass.measure(d, data)
    for r in data["cross"]:
        if r["scene"] == glass.SCENE and (
            any(d.glob("*/*/invalid.json"))
            or (
                root / f"round153/{glass.SCENE}/refnested_{g.SEED}/invalid.json"
            ).exists()
        ):
            print("quarantined", r["scene"], flush=True)
            continue
        g.run_one(d, r)
    mb.locked()
