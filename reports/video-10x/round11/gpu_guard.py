"""On this Mac writers use either PID lockfiles or flock. Publish both atomically on a free path."""

from common11 import r, b
import os
from contextlib import contextmanager
import fcntl
import time
import locknotify


@contextmanager
def master(task):
    wait = time.perf_counter()
    pid = os.getpid()
    private = r / f".gpu-bench-{pid}.pid"
    path = b.lock_path
    print(time.strftime("%T"), "waiting", task, pid, flush=True)
    # Pre-lock the same inode that will be visible at .gpu-bench.lock.
    # link(2) fails when a peer owns the name. Never replace another inode.
    with private.open("xb+") as handle:
        handle.write(f"{pid}\n".encode())
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_EX)
        ino = os.fstat(handle.fileno()).st_ino
        try:
            while True:
                try:
                    os.link(private, path)
                    break
                except FileExistsError:
                    locknotify.released(1)

            def verify():
                assert path.stat().st_ino == ino and int(path.read_text().strip()) == pid
                with path.open("rb") as test:
                    try:
                        fcntl.flock(test, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return
                    raise RuntimeError("GPU path not exclusively locked")

            verify()
            start = time.time()
            meter = dict(
                task=task,
                inode=ino,
                wait=time.perf_counter() - wait,
                begin=start,
                pid=pid,
                exclusive=True,
                shlock=True,
                method="PID hard link + fcntl.flock LOCK_EX, second fd verified",
            )
            print(time.strftime("%T"), "locked", task, pid, ino, flush=True)
            yield handle.fileno(), meter
            verify()
            meter.update(end=time.time())
            meter["wall"] = meter["end"] - start
        finally:
            if path.exists() and path.stat().st_ino == ino and int(path.read_text().strip()) == pid:
                path.unlink()
            fcntl.flock(handle, fcntl.LOCK_UN)
            private.unlink()
    print(time.strftime("%T"), "released", task, round(meter["wall"], 3), flush=True)
