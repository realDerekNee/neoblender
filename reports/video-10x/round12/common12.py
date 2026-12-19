"""Share the R11 exclusive flock and matched native reference runner."""

import sys
from pathlib import Path

p = Path(__file__).resolve().parent
r = p.parents[2] / ".experiment/r12"
q = p.parent / "round11"
sys.path.insert(0, str(q))
from common11 import b  # noqa: E402
import gpu_guard  # noqa: E402

gpu_guard.r = b.r = r
master = gpu_guard.master
b.stock = r.parent / "r11/select"

# User-requested handoff, effective after the in-flight second film.
# This local turnstile never locks or even opens the shared GPU path during
# cooldown. All our processes wait on the private file first.
from contextlib import contextmanager  # noqa: E402
import time  # noqa: E402
import fcntl  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402


@contextmanager
def fair_master(task):
    with (r / ".handoff").open("a+") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        gate.seek(0)
        # Initial release was made by the old runner, which writes its receipt
        # after unlocking. No other task's lock file is touched.
        prior = max([float(gate.read() or 0)] + [f.stat().st_mtime for f in p.glob("*-lock.json")])
        left = max(0.0, prior + 31.0 - time.time())
        if left:
            print(time.strftime("%T"), "Yield GPU to other teams before", task, round(left, 2), flush=True)
            time.sleep(left)
        ready = time.time()
        assert ready - prior >= 30.0
        try:
            with gpu_guard.master(task) as (fd, meter):
                meter["handoff"] = dict(previous_release_or_receipt=prior, ready=ready, cooldown=left)
                with (p / "handoffs.jsonl").open("a") as history:
                    history.write(json.dumps(dict(event="acquired", **meter)) + "\n")
                yield fd, meter
        finally:
            released = time.time()
            gate.seek(0)
            gate.truncate()
            gate.write(str(released))
            gate.flush()
            os.fsync(gate.fileno())
            with (p / "handoffs.jsonl").open("a") as history:
                history.write(json.dumps(dict(task=task, event="released", at=released)) + "\n")


master = fair_master
