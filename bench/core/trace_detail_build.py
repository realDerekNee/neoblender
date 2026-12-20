"""Re-use the frozen Studio adapter and render AOV hooks from R143.
Copy the selected renderer and merge, never discard the two adapter hooks.
"""

import shutil
import subprocess
import sys
from pathlib import Path

import product_metal as pm
import trace_cpu_film as cpu
from trace_schedule import swap


def build(n):
    src = pm.work / f"source-v{n}"
    old = pm.work / "source-v143"
    path = Path("crates/neoblender-render/src")
    assert not src.exists()
    shutil.copytree(old, src)
    for name in [
        "metal_pt.rs",
        "metal_pt.metal",
        "still_band.rs",
        "pathtracer/glass_detail.rs",
        "pathtracer/glass_flux.rs",
        "metal_still.rs",
    ]:
        shutil.copy2(path / name, src / path / name)
    # A three way merge preserves the benchmark-only Studio quality
    # constants and pre-filter dump. Never resolve conflicts silently.
    target = path / "pathtracer.rs"
    ancestor = pm.work / f"base-{n}.rs"
    ancestor.write_bytes(subprocess.check_output(["git", "show", f"0dae25b7:{target}"]))
    adapted = subprocess.check_output(
        ["git", "merge-file", "-p", old / target, ancestor, target]
    )
    (src / target).write_bytes(adapted)
    swap(
        src / target,
        "if let Some(class) = glass_class {",
        """if let Some(class) = glass_class {
                        if let Ok(path) = std::env::var("BENCH_DUMP_LINEAR") {
                            std::fs::write(std::path::Path::new(&path).with_extension("class"),class).unwrap();
                        }""",
    )
    for file in (src / "crates").rglob("*.rs"):
        file.touch()
    cpu.BUILD = src
    dest = pm.work / f"v{n}"
    dest.mkdir()
    exe = dest / "gpu_bench"
    shutil.copy2(cpu.build("gpu_bench"), exe)
    print(n, pm.digest(exe))


if __name__ == "__main__":
    build(int(sys.argv[1]))
