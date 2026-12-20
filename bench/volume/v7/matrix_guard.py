"""Wrap the audit's exact settings in the same resource guard as film captures."""

import os, sys
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
original = Path.cwd()
os.chdir(repo)
sys.path.insert(0, str(repo / "bench/volume/v2"))
from slot import base, lease, dispatch

args = sys.argv[1:]
r6 = args[:1] == ["--r6"]
if r6:
    args.pop(0)
binary = (original / args[0]).resolve()
args[0] = str(binary)
audit = repo / base / ("upstream-r6" if r6 else "upstream")
assert (binary == Path(lease.blender) and str(audit / "bench/physics/paired_cycles.py") in args) or (
    binary.parent == audit / ".audit" and binary.name.startswith("probe-")
)
out, _ = dispatch(args, base / "matrix-guard.log", pristine=True)
print(out, end="")
