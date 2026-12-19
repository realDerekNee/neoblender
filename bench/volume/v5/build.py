"""Build outside active render leases to keep the shared guard clear."""

import os, subprocess, sys, re
from pathlib import Path
from lease import local_slot

out = Path("target/vol5")
out.mkdir(parents=True, exist_ok=True)
with local_slot():
    for mode in sys.argv[1:]:
        if mode == "check":
            subprocess.run(["sh", "bench/volume/v3/check.sh"], check=True)
        elif mode in ("lib", "fastlib"):
            extra = ["--release"] if mode == "fastlib" else []
            proc = subprocess.run(
                [
                    "cargo",
                    "test",
                    *extra,
                    "--offline",
                    "--locked",
                    "-j",
                    "2",
                    "-p",
                    "neoblender-render",
                    "--lib",
                    "--no-run",
                ],
                stderr=subprocess.PIPE,
                text=True,
                env=dict(
                    os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"
                ),
            )
            print(proc.stderr, flush=True)
            proc.check_returncode()
            (out / ("bin" if not extra else "fastbin")).write_text(
                re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1]
            )
        elif mode == "release":
            subprocess.run(
                [
                    "cargo",
                    "build",
                    "--release",
                    "--offline",
                    "--locked",
                    "-j",
                    "2",
                    "--example",
                    "gpu_bench",
                    "--example",
                    "volume_frames",
                    "--example",
                    "volume_ir",
                ],
                env=dict(
                    os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"
                ),
                check=True,
            )
        else:
            raise ValueError(mode)
