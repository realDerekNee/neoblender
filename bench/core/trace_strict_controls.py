"""Factorial test of two unused shader paths. Force code generation only.
No culling radius or packet permutation is enabled at render time.
"""

import shutil
import sys
from pathlib import Path

import metal_batch as mb
import product_metal as pm
import trace_cpu_film as cpu
from product_linear import load
from trace_breakdown import dump, execute
from trace_glass_ab import SCENE, SEEDS
from trace_glass_ab import plan as original
from trace_schedule import swap
from trace_stable import validate

WORK = pm.work / "source-v151"
PROGRAM = pm.work / "v151/gpu_bench"
MODES = ["R7", "R8", "plain", "packets", "cull"]


def build():
    shutil.copytree(pm.work / "source-v150", WORK)
    host = Path("crates/neoblender-render/src/metal_pt.rs")
    for p in [host, host.with_suffix(".metal")]:
        shutil.copy2(p, WORK / p)
    p = WORK / host
    swap(p, "u8::from(glass_cull()),", "u8::from(bench_cull()),")
    swap(
        p,
        "u8::from(glass_packets() != 0),",
        'u8::from(std::env::var("BENCH_FEATURE").as_deref()==Ok("packets")),',
    )
    swap(p, "if glass_cull() {", "if bench_cull() {")
    swap(
        p,
        "fn glass_cull() -> bool {",
        """fn bench_cull()->bool{
        static VALUE:OnceLock<bool>=OnceLock::new();
        *VALUE.get_or_init(||std::env::var("BENCH_FEATURE").as_deref()==Ok("cull"))
    }
    fn glass_cull() -> bool {""",
    )
    PROGRAM.parent.mkdir()
    cpu.BUILD = WORK
    shutil.copy2(cpu.build("gpu_bench"), PROGRAM)


def plan(root):
    base = original(root)
    result = []
    for i, seed in enumerate((*SEEDS, *reversed(SEEDS))):
        modes = MODES[i % 5 :] + MODES[: i % 5]
        if i == 5:
            modes = modes[::-1]
        for key in modes:
            v = key if key == "R7" else "R8"
            rec = next(b for b in base if b["step"] == i and b["version"] == v)
            j = rec["run"] | {"mode": f"ref{key}_{i}_{seed}"}
            if key not in ("R7", "R8"):
                j.update(
                    program=str(PROGRAM),
                    settings=j["settings"] | {"BENCH_FEATURE": key},
                )
            result.append(
                {
                    "run": j,
                    "version": key,
                    "step": i,
                    "expected": rec["expected"],
                    "sha": pm.digest(Path(j["program"])),
                }
            )
    return result


def main(root, action):
    d = root / "round151"
    jobs = plan(root)
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        dump(d / "batch.json", jobs)
        mb.quiet.MAX_JOB_SECONDS = 245
        mb.batch(d, str(root), "worker")
        return
    assert action == "worker"
    mb.locked()
    assert load(d / "batch.json") == jobs
    for rec in jobs:
        job = rec["run"]
        print(job["mode"], flush=True)
        r = execute(d, **(job | {"program": Path(job["program"])}))
        assert not r["drift"] and not any(r["limits"])
        log = (d / SCENE / job["mode"] / "gpu.log").read_text()
        validate(job, log)
        assert r["linear_hash"] == rec["expected"]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        main(Path(sys.argv[1]).resolve(), sys.argv[2])
