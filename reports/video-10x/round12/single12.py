"""One GPU measurement at a time. Interrupt the child and unwind the lock before ten minutes."""

import signal
from contextlib import contextmanager
from common12 import master


def deadline(signum, frame):
    raise TimeoutError("540 s deadline for a single GPU measurement, do not publish an unfinished group")


@contextmanager
def measure(name):
    with master(name) as (fd, meter):
        old = signal.signal(signal.SIGALRM, deadline)
        meter["deadline_s"] = 540
        signal.setitimer(signal.ITIMER_REAL, 540)
        try:
            yield fd, meter
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    assert meter["wall"] < 600
