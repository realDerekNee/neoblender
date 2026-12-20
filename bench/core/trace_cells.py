"""Use the very same Metal and Rust lookup implementations in both adapters."""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cpu_film as cpu
import trace_general as g
from product_linear import load
from trace_breakdown import dump
from trace_schedule import swap

EXE = g.pr.LOCAL / "production155"
BUILD = pm.work / "production-155"
STUDIO = pm.work / "v155/gpu_bench"


def until(s, a, b):
    pos = s.index(a)
    return s[pos : s.index(b, pos)]


def build():
    shutil.copytree(g.BUILD, BUILD)
    lib = Path("crates/neoblender-render/src")
    metal = lib / "metal_pt.metal"
    host = lib / "metal_pt.rs"
    new = metal.read_text()
    path = BUILD / metal
    for a, b in [
        ("inline float2 tab_e(", "inline float table_lerp3("),
        ("inline float tab_s_ior(", "inline float3 energy_multiplier("),
    ]:
        swap(path, until(path.read_text(), a, b), until(new, a, b))
    h = BUILD / host
    s = h.read_text()
    pos = s.index("    let lib = if let Some(lib) = false.then")
    a = s.index("    let t = tables();\n    let mut tab:")
    b = s.index("    let sobol: Vec", a)
    assert pos < a < b
    s = (
        s[:pos]
        + s[a:b]
        + """    let cells=if std::env::var("NB_CORE_BSDF_CELLS").as_deref()==Ok("1") {
        let cells=append_bsdf_cells(&mut tab,t);
        eprintln!("nb: packed GGX tables offset={cells}");
        cells
    } else {0};
"""
        + s[pos:a]
        + s[b:]
    )
    h.write_text(s)
    swap(
        h,
        "fn init() -> Result<Gpu, String> {",
        until(
            host.read_text(),
            "// Optional layout for the common",
            "fn init() -> Result<Gpu, String> {",
        )
        + "fn init() -> Result<Gpu, String> {",
    )
    swap(
        h,
        "#define NB_DIRECT_ID {}\\n{pinned}",
        "#define NB_DIRECT_ID {}\\n#define NB_BSDF_CELLS {cells}\\n{pinned}",
    )
    for f in (BUILD / "crates").rglob("*.rs"):
        f.touch()
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("production"), EXE)


def plan(root):
    jobs = []
    data = g.plan(root)
    for i, rec in enumerate(q for q in data["jobs"] if q["variant"] == "base"):
        k = rec["scene"]
        middle = [
            ("cells", {"NB_CORE_BSDF_CELLS": "1"}),
            ("split", {"NB_CORE_GLASS_STRATA": "split"}),
        ]
        for label, feature in [
            ("base", {}),
            *(middle if i % 2 else reversed(middle)),
            ("end", {}),
        ]:
            j = rec["job"]
            tag = f"ref{label}_31567"
            if k in g.PRODUCTS:
                j = j | {
                    "settings": j["settings"] | feature,
                    "mode": tag,
                    "program": str(STUDIO),
                }
            else:
                j = j | {"tag": "r155_" + tag}
            jobs.append(
                rec
                | {
                    "variant": label,
                    "job": j | {"seed": 31567},
                    "flags": rec["flags"] | feature,
                }
            )
    return data | {
        "studio": pm.digest(STUDIO),
        "adapter": pm.digest(EXE),
        "jobs": jobs,
        "seed": 31567,
    }


def run(root, action):
    d = root / "round155"
    jobs = plan(root)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", jobs)
        mb.quiet.MAX_JOB_SECONDS = 260
        mb.batch(d, str(root), "worker")
        return
    assert action == "worker" and jobs == load(d / "batch.json")
    mb.locked()
    for rec in jobs["jobs"]:
        g.run_one(d, rec, EXE)
        if rec["variant"] == "cells":
            key = rec["job"]["mode" if rec["scene"] in g.PRODUCTS else "tag"]
            assert (
                "packed GGX tables offset="
                in (d / rec["scene"] / key / "gpu.log").read_text()
            )


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(Path(sys.argv[1]).resolve(), sys.argv[2])
