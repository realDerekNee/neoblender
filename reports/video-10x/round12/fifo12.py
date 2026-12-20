"""Take one ticket in the Mac mini's shared FIFO. Keep our independent flock check."""

import fcntl
import importlib.util
import os
import time
from contextlib import contextmanager

from common12 import b

helper = b.lock_path.parent / "neoblender-renderer/tools/gpu_lock.py"


@contextmanager
def queued(task):
    spec = importlib.util.spec_from_file_location("mac_gpu_queue", helper)
    queue = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(queue)
    assert os.path.realpath(queue.LOCK) == os.path.realpath(b.lock_path)
    pid = os.getpid()
    print(time.strftime("%T"), "FIFO waiting", task, pid, flush=True)
    wait = time.perf_counter()
    with queue.gpu_lock(task), b.lock_path.open("rb") as lock:
        start = time.time()
        fd = lock.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ino = os.fstat(fd).st_ino
        assert int(lock.read()) == pid
        with b.lock_path.open("rb") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise RuntimeError("GPU not exclusively locked")
        meter = dict(
            task=task,
            inode=ino,
            wait=time.perf_counter() - wait,
            begin=start,
            pid=pid,
            exclusive=True,
            shlock=True,
            method="shared gpu_lock FIFO + verified flock",
        )
        print(time.strftime("%T"), "locked", task, pid, ino, flush=True)
        yield fd, meter
        assert b.lock_path.stat().st_ino == ino and int(b.lock_path.read_text()) == pid
        meter.update(end=time.time())
        meter["wall"] = meter["end"] - start
    print(time.strftime("%T"), "released", task, round(meter["wall"], 3), flush=True)
