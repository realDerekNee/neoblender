"""Use this branch's shared lock for the native suites at the picked revision."""

from pathlib import Path
import os, re, subprocess, shutil, sys
from lease import local_slot, run
from references import base

d = base / "port-tests"
d.mkdir(exist_ok=True, parents=True)
with local_slot():
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    print("revision", rev, flush=True)
    proc = subprocess.run(
        [
            "cargo",
            "test",
            "--offline",
            "--locked",
            "--release",
            "-j",
            "2",
            "-p",
            "neoblender-render",
            "--lib",
            "--no-run",
        ],
        env=dict(os.environ, CARGO_PROFILE_RELEASE_LTO="false", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8"),
        stderr=subprocess.PIPE,
        text=True,
    )
    print(proc.stderr[-1100:], flush=True)
    proc.check_returncode()
    exe = Path(re.search(r"Executable unittests .*? \((.+)\)", proc.stderr)[1])
    target = d / exe.name
    shutil.copy2(exe, target)
    (d / "revision.txt").write_text(rev + "\n")
for name, mode, flags in [
    ("all", "0", []),
    ("physics", "1", ["physics_", "--include-ignored"]),
    ("mean", "0", ["mean_check"]),
]:
    result = run(
        [target, *flags, "--test-threads=2"], d / (name + ".log"), DENOISE="0", NB_PHYSICS_REFERENCE=mode
    )
    print(name, result.strip().splitlines()[-1], flush=True)
