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


def main():
    root = Path(sys.argv[1]).resolve()
    job = commands(root)
    dest = Path(sys.argv[2]).resolve()
    dest.mkdir(exist_ok=True, parents=True)
    if sys.argv[3] == "worker":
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
        receipt = json.loads((dest / "lease.json").read_text())
        ok = json.loads((dest / "completed.json").read_text())
        assert ok == todo[: len(ok)]
        for label in ok:
            target = job[label][0] / "lease.json"
            target.write_text(
                json.dumps({**receipt, "shared": ok, "group": label}, indent=2)
            )
        if todo != ok:
            raise SystemExit(f"Incomplete group, first failed job {todo[len(ok)]}")


if __name__ == "__main__":
    main()
