"""Replace only the publication step of the existing fair lock with a single kqueue waiter."""

import ctypes
import errno
import fcntl
import os
import time
from contextlib import contextmanager
from common12 import b, r


def publisher():
    publish = ctypes.CDLL(str(r / "link12.dylib")).wait_publish
    publish.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    publish.restype = ctypes.c_int
    return publish


@contextmanager
def event_master(task):
    """Same private inode, PID, flock, second-descriptor verification and cleanup as gpu_guard."""
    wait = time.perf_counter()
    pid = os.getpid()
    source = r / f".gpu-bench-{pid}.pid"
    target = b.lock_path
    publish = publisher()
    print(time.strftime("%T"), "waiting", task, pid, flush=True)
    with source.open("xb+") as handle:
        handle.write(f"{pid}\n".encode())
        handle.flush()
        fd = handle.fileno()
        fcntl.flock(fd, fcntl.LOCK_EX)
        ino = os.fstat(fd).st_ino

        def ours():
            try:
                return target.stat().st_ino == ino and target.read_text().strip() == str(pid)
            except FileNotFoundError:
                return False

        try:
            while True:
                status = publish(os.fsencode(source), os.fsencode(target))
                if not status:
                    break
                if status != errno.EAGAIN:
                    raise OSError(status, os.strerror(status))
            assert ours()
            with target.open("rb") as test:
                try:
                    fcntl.flock(test, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("second descriptor unexpectedly acquired lock")
            meter = dict(
                task=task,
                inode=ino,
                wait=time.perf_counter() - wait,
                begin=time.time(),
                pid=pid,
                exclusive=True,
                shlock=True,
                method="one kqueue waiter, PID hard link + fcntl.flock LOCK_EX, second fd verified",
            )
            print(time.strftime("%T"), "locked", task, pid, ino, flush=True)
            yield fd, meter
            assert ours()
            meter.update(end=time.time())
            meter["wall"] = meter["end"] - meter["begin"]
        finally:
            if ours():
                target.unlink()
            fcntl.flock(fd, fcntl.LOCK_UN)
            source.unlink()
    print(time.strftime("%T"), "released", task, round(meter["wall"], 3), flush=True)
