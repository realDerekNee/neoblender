"""Rebuild cross-scene tables, paired prices and charts offline, after the GPU turn.

Every script runs on a new interpreter because the published physics checker
changes the working directory. Reuse only verified local data. Never render.
"""

import subprocess
import sys
from pathlib import Path

from product_linear import load
from trace_kernel_ledger import ALL


def run(root):
    def step(tool, *args):
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("trace_" + tool + ".py")),
            str(root),
            *map(str, args),
        ]
        print(tool, *args, flush=True)
        subprocess.run(cmd, check=True)

    receipt = root / "round158/main/lease.json"
    assert 0 < load(receipt)["seconds"] < 600
    step("detail_gate", 159)
    step("strata_ledger", 159, "--r8")
    step("strata_figures", 159, "refnested")
    step("ordered_report")
    step("export_consistency", *ALL)
    for n in ALL:
        step("matrix", n, "partial", *(["fig"] if n == 153 else []))
    step("kernel_ledger")
    step("scene_summary")
    step("grid_outcomes")
    step("holdout_detail")
    step("phone_history", "--r8")


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
