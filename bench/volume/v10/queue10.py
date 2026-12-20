"""Allow independent film jobs to wait in Studio FIFO. Never run two at once.

Port checks and diagnostics stay under the legacy local gate. On a busy
Studio one full-film preset per shot can wait independently. Each short
process still takes a fresh tail ticket and the exclusive GPU lock.
"""

import fcntl
from contextlib import contextmanager
from film10 import *


@contextmanager
def applicant(scene):
    with (base / (".waiting-" + scene)).open("a+") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        yield


def schedule(build, jobs):
    shots = {p.split(",")[1] for p in jobs}
    assert len(shots) == 1 and shots <= {"phone", "perfume", "stage"}
    scene = shots.pop()
    q = slot.quiet.LOCK.parent / ".gpu-queue"
    other = [p for p in q.iterdir() if p.name[0].isdigit()]
    if len(other) >= 5:
        slot.lease.local_slot = lambda: applicant(scene)
    assert slot.turn.__name__ == "fifo"
    for p in jobs:
        run(build, p)


if __name__ == "__main__":
    schedule(sys.argv[1], sys.argv[2:])
