"""Orthogonal per-bounce variants. Both preserve the estimator and the sample stream."""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cpu_film as cpu
import trace_gate as gate
import trace_general as g
from product_linear import load
from trace_breakdown import dump
from trace_cells import until
from trace_schedule import swap

EXE = g.pr.LOCAL / "production160"
BUILD = pm.work / "production-160"
STUDIO = pm.work / "v160/gpu_bench"
SEED = 49367
REV = "210a718e781a"


def build():
    shutil.copytree(g.BUILD, BUILD)
    lib = Path("crates/neoblender-render/src")
    metal, host = lib / "metal_pt.metal", lib / "metal_pt.rs"
    src = metal.read_text()
    path = BUILD / metal
    # The adapter also reads individual Sobol dimensions in its extra material
    # samplers. Port both scalar and vector entry points together.
    swap(
        path,
        until(path.read_text(), "inline uint sobol(", "inline float next1("),
        until(src, "#ifndef NB_SOBOL4", "inline float next1("),
    )
    for line in [
        "    float4 r = eval_lobe(l, wi, wo, trans, use_directional(c));",
        "        float4 r = compensated_lobe(c, c.lobes[i], wi, wo, geo_trans);",
    ]:
        end = src.index(line)
        swap(path, line, src[src.rindex("#if NB_REFLECT_SUPPORT", 0, end) : end] + line)
    p = BUILD / host
    fun = until(
        host.read_text(),
        "// Transpose only the byte",
        "// Optional layout for the common",
    )
    swap(
        p,
        "fn init() -> Result<Gpu, String> {",
        fun
        + """fn init() -> Result<Gpu, String> {
    let sobol4=u8::from(std::env::var("NB_CORE_SOBOL4").as_deref()==Ok("1"));
    let support=u8::from(std::env::var("NB_CORE_REFLECT_SUPPORT").as_deref()==Ok("1"));
    let phys=crate::pathtracer::reciprocal_bsdf();
    eprintln!("nb: bounce sobol4={sobol4} support={support} reciprocal={phys}");""",
    )
    swap(
        p,
        "#define NB_DIRECT_ID {}\\n{pinned}",
        "#define NB_DIRECT_ID {}\\n#define NB_SOBOL4 {sobol4}\\n#define NB_REFLECT_SUPPORT {support}\\n{pinned}",
    )
    swap(
        p,
        "    let sobol: Vec<u32> = SOBOL_BYTES.iter().flatten().flatten().copied().collect();",
        "    let sobol = sobol_words(sobol4 != 0);",
    )
    for f in (BUILD / "crates").rglob("*.rs"):
        f.touch()
    cpu.BUILD = BUILD
    shutil.copy2(cpu.build("production"), EXE)


def plan(root):
    data = g.plan(root)
    jobs = []
    for i, r in enumerate(q for q in data["jobs"] if q["variant"] == "base"):
        k = r["scene"]
        modes = [("vec", 1, 0), ("hemi", 0, 1), ("both", 1, 1)]
        modes = modes[i % 3 :] + modes[: i % 3]
        if i >= 3:
            modes.reverse()
        for label, a, b in [("base", 0, 0), *modes, ("end", 0, 0)]:
            opts = {"NB_CORE_SOBOL4": str(a), "NB_CORE_REFLECT_SUPPORT": str(b)}
            j = r["job"] | {"seed": SEED}
            name = f"ref{label}_{SEED}"
            if k in g.PRODUCTS:
                j = j | {
                    "program": str(STUDIO),
                    "mode": name,
                    "settings": j["settings"] | opts,
                }
            else:
                j = j | {"tag": "r160_" + name, "spp": 32 if k in g.pr.SCENES else 8}
            jobs.append(r | {"variant": label, "job": j, "flags": r["flags"] | opts})
    return data | {
        "seed": SEED,
        "studio": pm.digest(STUDIO),
        "adapter": pm.digest(EXE),
        "jobs": jobs,
    }


def main(root, action):
    d = root / "round160"
    audit = root / gate.FOLDER / REV
    assert gate.R8 and (audit / "manifest.json").exists()
    batch = plan(root)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", batch)
        mb.quiet.MAX_JOB_SECONDS = 395
        mb.batch(d, str(root), "worker", "--r8")
        shutil.copy2(d / "lease.json", audit / "lease.json")
        gate.main(root, "score", REV)
        return
    mb.locked()
    assert action == "worker" and load(d / "batch.json") == batch
    for rec in batch["jobs"]:
        g.run_one(d, rec, EXE)
        j = rec["job"]
        if rec["variant"] not in ("base", "end"):
            log = (
                d / rec["scene"] / j.get("tag", j.get("mode")) / "gpu.log"
            ).read_text()
            assert (
                f"nb: bounce sobol4={rec['flags']['NB_CORE_SOBOL4']} support={rec['flags']['NB_CORE_REFLECT_SUPPORT']}"
                in log
            )
    mb.locked()
    gate.main(root, "worker", REV)
    mb.locked()


if __name__ == "__main__":
    if sys.argv[1] == "audit":
        assert gate.R8
        gate.CYCLES = "physics-r8/a9bfb067a66b"
        gate.main(Path(sys.argv[2]).resolve(), "build", REV)
    elif sys.argv[1] == "build":
        build()
    else:
        main(Path(sys.argv[1]).resolve(), sys.argv[2])
