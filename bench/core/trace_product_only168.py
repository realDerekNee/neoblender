"""A fresh ticket for the two independent product pairs only. Never restart a failed reader."""

import sys
import time
from pathlib import Path

from trace_pair162 import dump, load, mb, product_only


def run(root, op, end_wall):
    d = root / "round162"
    t = d / "product_only"
    assert load(d / "ticket3/rejected.json")["eligible"] is False
    assert not (d / "ticket4").exists()
    if op == "run":
        assert not t.exists()
        t.mkdir()
        mb.quiet.MAX_JOB_SECONDS = 505
        mb.batch(t, str(root), "worker", str(end_wall))
    elif op == "worker":
        mb.locked()
        left = min(485.0, end_wall - time.time() - 5)
        deadline = time.monotonic() + left
        product_only(root, t, deadline)
        if (d / "strict-plan.json").is_file() and deadline - time.monotonic() >= 74:
            from trace_reference168 import fill

            fill(root, t, deadline)
        mb.locked()
        dump(t / "done.json", {"reserved": left, "cutoff": end_wall})


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3]))
