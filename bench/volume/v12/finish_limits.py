"""Resume only unverified seeds. A competing process invalidates the whole
child. Return the FIFO ticket, quarantine that child, then queue from scratch."""

from run12 import *
from measure import body
from limits import score
from sources import groups
import numpy as np
from pathlib import Path


def items():
    for i in range(4):
        for tag, control in [("groups", "groups"), ("unlimited", "unlimited")]:
            yield tag, i, [141211 + 1193 * k for k in range(8 * i, 8 * i + 8)], control
    for tag, control in [("widegroups", "groups"), ("bodyfree", "unlimited")]:
        yield tag, 0, [240713 + 1483 * k for k in range(6)], control
    for i in range(4):
        yield "uncapped", i, [61001 + 1031 * k for k in range(8 * i, 8 * i + 8)], None


def work(item, r, attempt):
    tag, i, seeds, control = item
    name = f"check-{tag}-{i}-{attempt}"
    if control:
        z = refs / "rejected" / name
        z.mkdir(exist_ok=False)
        box = [*body, 256] if len(seeds) == 6 else [796, 707, 32, 32, 1024]
        jobs = [[36, *box, s, z / f"{tag}-{s}.npz"] for s in seeds]
        reference(name, jobs, runner=r, control=control)
        for *_, f in jobs:
            with np.load(f) as data:
                a = [n.split(".")[1] for n in data["names"] if n.endswith(".R")]
                print(tag, a, flush=True) if f == jobs[0][-1] else None
                assert all(
                    any(c.endswith(k) for c in a) for k in ["Spot", "Key", "Area"]
                ), a
        for *_, f in jobs:
            assert not (refs / f.name).exists()
            f.rename(refs / f.name)
        z.rmdir()
    else:
        four = [[36, f"n-{s}", 1024, s, 806, 717, 12, 12] for s in seeds]
        src = launch(
            r,
            name,
            four,
            build="amounts",
            NB_BRANCH_LEDGER=1,
            NB_PROBE_CYCLES_JSON=root / "limit.json",
        )
        for f in src.glob("n-*"):
            dst = root / tag / f.name
            assert not dst.exists()
            f.rename(dst)
    (proof / f"cert-{tag}-{i}.txt").write_text(name + "\n")


def resume():
    (root / "uncapped").mkdir(exist_ok=True)
    jobs = [
        row for row in items() if not (proof / f"cert-{row[0]}-{row[1]}.txt").exists()
    ]
    attempt = 0
    while jobs:
        attempt += 1
        assert attempt <= 14 and not slot.stop.exists()
        try:
            with ticket("lamp-" + str(os.getpid()) + "-" + str(attempt), 137) as r:
                start = time.monotonic()
                while jobs and time.monotonic() - start < 90:
                    work(jobs[0], r, f"{os.getpid()}-{attempt}")
                    jobs.pop(0)
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
            print("Unclean child rejected. Requesting a new FIFO ticket.", flush=True)
    score()
    groups()


if __name__ == "__main__":
    resume()
