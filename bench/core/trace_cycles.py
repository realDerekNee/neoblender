"""Render the same 720p Studio exports on Cycles Metal under the shared queue."""

import os
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
from product_linear import load
from trace_breakdown import SAFE, dump


def config(root):
    # Exact physical settings from the checked R2 transport budget, plus
    # accurate, high-quality GPU OIDN on both engines for these final stills.
    settings = load(root / "round56/cycles/plan.json")["cycles"]
    reference = load(root / "physics-r2/c5bf6344c293/cycles/physics/plan.json")[
        "cycles"
    ]
    for key, value in reference.items():
        if key != "use_denoising":
            assert settings[key] == value
    assert (
        not settings["use_adaptive_sampling"]
        and settings["use_denoising"]
        and settings["denoising_use_gpu"]
    )
    cases = {}
    for scene in SAFE:
        blend = root.parent / "round1/eq6/blend" / (scene + ".blend")
        nb = pm.work / "scenes" / (scene + ".nb")
        for seed in pm.seeds:
            cases[f"{scene}_{seed}"] = {
                "blend": str(blend),
                "blend_sha256": pm.digest(blend),
                "nb": str(nb),
                "sha256": pm.digest(nb),
                "seed": seed,
                "w": 1280,
                "h": 720,
                "spp": 128,
            }
    return {"cycles": settings, "cases": cases}


def verify(d, spec):
    assert spec == load(d / "plan.json")
    records = load(d / "actual.json")
    assert set(records) == set(spec["cases"])
    for key, row in records.items():
        v = spec["cases"][key]
        assert row["settings"] == {
            **spec["cycles"],
            "samples": v["spp"],
            "seed": v["seed"],
        }
        assert row["devices"] and len(row["ms"]) == 3 and min(row["ms"]) > 0
        assert row["shape"] == [v["h"], v["w"], 3]
        assert (d / (key + ".f32")).stat().st_size == v["h"] * v["w"] * 12
    return records


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    d = root / "round68/cycles"
    sl = d / "cycles128.py"
    spec = config(root)
    if sys.argv[2] == "run":
        d.mkdir(parents=True, exist_ok=False)
        sl.write_text(pm.blender_script())
        dump(d / "plan.json", spec)
        mb.batch(d, str(root), "worker")
        verify(d, spec)
    elif sys.argv[2] == "worker":
        mb.locked()
        assert load(d / "plan.json") == spec and sl.read_text() == pm.blender_script()
        mb.run_child(
            [
                mb.BLENDER,
                "--background",
                "--factory-startup",
                "--python-exit-code",
                "2",
                "--python",
                str(sl),
                "--",
                str(d / "plan.json"),
            ],
            os.environ,
            d / "blender.log",
        )
        verify(d, spec)
    elif sys.argv[2] == "plan":
        print(list(spec["cases"]))
    else:
        raise SystemExit(2)
