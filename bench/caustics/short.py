"""Build a separate test-only 16-spp pilot. Do not touch the checked-out kernel."""

import shutil
import subprocess
from pathlib import Path

root = Path("target/caustics-studio")
src = root / "crates/neoblender-render/src"
dest = Path("target/caustics/short")
dest.mkdir(parents=True, exist_ok=True)
saved = {}
try:
    for f, changes in {
        "metal_pt.rs": [
            ("if train && s0 < 32 {", "if train && s0 < 16 {"),
            (".min(32 - s0);", ".min(16 - s0);"),
        ],
        "metal_pt.metal": [
            ("P.sample_start < 32u", "P.sample_start < 16u"),
            ("sample_index - 32u", "sample_index - 16u"),
        ],
    }.items():
        path = src / f
        saved[path] = text = path.read_text()
        for before, after in changes:
            assert text.count(before) == (2 if before == "P.sample_start < 32u" else 1)
            text = text.replace(before, after)
        path.write_text(text)
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--offline",
            "--target-dir",
            "target/caustics-build",
            "--manifest-path",
            str(root / "Cargo.toml"),
            "-p",
            "neoblender-render",
            "--example",
            "gpu_bench",
        ],
        check=True,
    )
    shutil.copy2("target/caustics-build/release/examples/gpu_bench", dest / "gpu_bench")
finally:
    for path, text in saved.items():
        path.write_text(text)
