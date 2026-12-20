"""Allow independent film jobs to wait in Studio FIFO. Never run two at once.

The default applicant, including the stage and port tests, stays under
the legacy local gate. On a busy Studio a new full-film preset for phone
or perfume may wait on its own lock. All three still take a fresh tail
ticket for each process and share the same exclusive GPU lock.
"""

import fcntl
from contextlib import contextmanager
from film10 import *
from fifo10 import first


@contextmanager
def applicant(scene):
    with (base / (".waiting-" + scene)).open("a+") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        yield


def schedule(build, jobs):
    shots = {p.split(",")[1] for p in jobs}
    assert len(shots) == 1 and shots <= set(["phone", "perfume"])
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
