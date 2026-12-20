"""Accept only the pinned audit process or its Blender reference under our shared lease."""

import os, sys
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
original = Path.cwd()
os.chdir(repo)
for name in ("v2", "v7"):
    sys.path.insert(0, str(repo / "bench" / "volume" / name))
import slot

slot.base = base = repo / "target" / "vol10"
from fifo10 import install

install(base)
args = sys.argv[1:]
binary = (original / args[0]).resolve()
args[0] = str(binary)
audit = base / "upstream-r8"
if binary == Path(slot.lease.blender):
    assert str(audit / "bench/physics/paired_cycles.py") in args
    args[1:1] = ["-t", "4"]
else:
    assert binary.parent == audit / ".audit" and binary.name.startswith("probe-")
out, _ = slot.dispatch(
    args, base / "matrix-guard.log", pristine=True, min_disk=5, NB_BENCH_MIN_DISK_MIB="4096"
)
print(out, end="")
