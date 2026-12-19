"""Run an R3 audit probe with the shared local render lease and fault monitoring."""

import os, sys, time
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / "bench/volume/v2"))
sys.path.insert(0, str(repo / "bench/core"))
import lease, quiet

lease.root = repo / "target/vol2"
expected = (repo / "../../.gpu-bench.lock").resolve()
assert quiet.LOCK == expected
args = sys.argv[1:]
binary = Path(args[0]).resolve()
audit = repo / "target/vol5/upstream"
assert (binary == Path(lease.blender) and str(audit / "bench/physics/paired_cycles.py") in args) or (
    binary.parent == audit / ".audit" and binary.name.startswith("probe-")
)
with lease.local_slot(), quiet.prepared_pid() as candidate:
    start = time.monotonic()
    rc = quiet.run_guarded(args, dict(os.environ), False, True, 55, candidate)
    if rc == 0:
        time.sleep(max(2.0, min(13.0, 0.5 * (time.monotonic() - start))))
sys.exit(rc)
