"""One GPU measurement at a time. Interrupt the child and unwind the lock before ten minutes."""

import signal
from contextlib import contextmanager
from unittest.mock import patch
from common12 import gpu_guard, master, r
from event12 import event_master
from fifo12 import helper, queued


def deadline(signum, frame):
    raise TimeoutError("540 s deadline for a single GPU measurement, do not publish an unfinished group")


@contextmanager
def measure(name):
    backend = event_master if (r / "link12.dylib").exists() else gpu_guard.master
    if helper.exists():
        backend = queued
    with patch.object(gpu_guard, "master", backend), master(name) as (fd, meter):
        old = signal.signal(signal.SIGALRM, deadline)
        meter["deadline_s"] = 540
        signal.setitimer(signal.ITIMER_REAL, 540)
        try:
            yield fd, meter
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)
    assert meter["wall"] < 600
