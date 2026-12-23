"""Run several short jobs within a single bounded renderer-core turn.

Only use this for prebuilt snapshots. No builds or scoring inside the lease.
Results from jobs completed before a driver fault or timeout need a valid
group receipt before they can be used. Skip already receipted subgroups.
"""

import json
import runpy
import sys
import traceback
from pathlib import Path

import metal_batch as mb

here = Path(__file__).resolve().parent


def commands(root):
    stage = root / "round56"
    return {
        "incoming": (root / "round59", "incoming", "incoming"),
        "adaptive": (root / "round57", "adaptive_pair", "adaptive"),
        "fixtures": (root / "round53/neo", "r2_timing", "neo"),
        "cycles": (root / "round53/cycles", "r2_timing", "cycles"),
        "layers": (root / "round52", "layer_means", "682170f"),
        **{
            "product_" + x: (stage / x, "product_metal", x)
            for x in ["core", "reference", "cycles", "candidate", "ablations"]
        },
    }


def publish_receipts(job, dest, todo):
    receipt = json.loads((dest / "lease.json").read_text())
    ok = json.loads((dest / "completed.json").read_text())
    assert ok == todo[: len(ok)] and 0 < receipt["seconds"] < 600
    for label in ok:
        target = job[label][0] / "lease.json"
        # The output names need not match the group, e.g. a candidate
        # writes to queued/. Create the receipt directory independently.
        target.parent.mkdir(parents=True, exist_ok=True)
        expected = {**receipt, "shared": ok, "group": label}
        if target.exists():
            if json.loads(target.read_text()) != expected:
                raise FileExistsError(target)
        else:
            with target.open("x") as f:
                json.dump(expected, f, indent=2)
    if todo != ok:
        raise SystemExit(f"Incomplete group, first failed job {todo[len(ok)]}")


def main():
    root = Path(sys.argv[1]).resolve()
    job = commands(root)
    dest = Path(sys.argv[2]).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    if sys.argv[3] == "receipts":
        publish_receipts(job, dest, sys.argv[4:])
    elif sys.argv[3] == "worker":
        todo = sys.argv[4:]
        ok = []
        for label in todo:
            mb.locked()
            _, script, variant = job[label]
            sys.argv = [str(here / (script + ".py")), str(root), "worker", variant]
            try:
                runpy.run_path(sys.argv[0], run_name="__main__")
            except (AssertionError, ValueError, RuntimeError, OSError, KeyError):
                # Do not issue more commands on a potentially faulty GPU.
                traceback.print_exc()
                break
            ok.append(label)
        (dest / "completed.json").write_text(json.dumps(ok))
    else:
        todo = [
            label
            for label in sys.argv[3:]
            if not (job[label][0] / "lease.json").exists()
        ]
        if not todo:
            return
        if (dest / "completed.json").exists():
            raise FileExistsError(dest)
        mb.batch(dest, str(root), str(dest), "worker", *todo)
        publish_receipts(job, dest, todo)


if __name__ == "__main__":
    main()
