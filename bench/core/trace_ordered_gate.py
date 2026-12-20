"""One shared ticket. Native audits run unmodified after the timed jobs."""

import os
import shutil
import sys
from pathlib import Path

import metal_batch as mb
import trace_border as border
import trace_gate as gate
import trace_ordered as ordered
from product_linear import load
from trace_breakdown import dump

REV = "a9bfb067a66b"


def main(root, action):
    assert gate.R8
    audit = root / gate.FOLDER / REV
    d = root / "round158"
    b = root / "round159"
    if action == "run":
        assert (d / "PLAN.md").exists() and not (d / "batch.json").exists()
        assert (audit / "manifest.json").exists() and not (
            audit / "lease.json"
        ).exists()
        assert (b / "PLAN.md").exists() and not (b / "batch.json").exists()
        candidate = border.plan(root)
        dump(d / "batch.json", ordered.plan(root))
        dump(b / "batch.json", candidate)
        mb.quiet.MAX_JOB_SECONDS = 465
        mb.batch(d, str(root), "worker", "--r8")
        shutil.copy2(d / "lease.json", audit / "lease.json")
        shutil.copy2(d / "lease.json", b / "lease.json")
        gate.main(root, "score", REV)
        return
    assert action == "worker"
    mb.locked()
    assert load(d / "batch.json") == ordered.plan(root)
    ordered.run(root, "worker")
    border.run(root)
    here = Path.cwd()
    try:
        gate.main(root, "worker", REV)
    finally:
        os.chdir(here)
    mb.locked()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
