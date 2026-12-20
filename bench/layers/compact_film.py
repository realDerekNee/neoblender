"""Keep the renderer's raw multilayer film off disk while archiving.

The renderer opens layer.part, writes one NBF, then renames it to layer.nbf.
For a single invocation with no catcher reread we can use a private FIFO.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gzip
import hashlib
import os
import stat
import time


def _drain(source, target):
    digest = hashlib.sha256()
    failure = None
    while block := source.read(1 << 20):
        digest.update(block)
        if failure is None:
            try:
                if target.write(block) != len(block):
                    raise IOError("short archive write")
            except Exception as exc:
                # An I/O failure must not leave the renderer blocked in write.
                failure = exc
    if failure is not None:
        raise failure
    return digest.digest()


def compact(folder, render):
    partial = folder / "layer.part"
    film = folder / "layer.nbf"
    output = folder / "layer.nbf.gz"
    temp = folder / "layer.nbf.gz.tmp"
    if os.path.lexists(film) or os.path.lexists(output):
        raise FileExistsError("existing layer result")
    os.mkfifo(partial, 0o600)
    identity = partial.lstat()

    def own_fifo(path):
        try:
            current = path.lstat()
        except FileNotFoundError:
            return False
        return stat.S_ISFIFO(current.st_mode) and os.path.samestat(current, identity)

    try:
        with ExitStack() as stack:
            dest = stack.enter_context(gzip.open(temp, "xb", compresslevel=1))
            reader = stack.enter_context(os.fdopen(os.open(partial, os.O_RDONLY | os.O_NONBLOCK), "rb"))
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            # Hold a writer until render() returns so a failed launch also
            # delivers EOF and the reader cannot exit before the first byte.
            sentinel = os.open(partial, os.O_WRONLY | os.O_NONBLOCK)
            try:
                os.set_blocking(reader.fileno(), True)
                task = pool.submit(_drain, reader, dest)
                render()
                finished = time.perf_counter()
            finally:
                os.close(sentinel)
            expected = task.result()
            if not own_fifo(film) or expected == hashlib.sha256().digest():
                raise IOError("renderer did not publish a complete film")
        with gzip.open(temp, "rb") as check:
            if hashlib.file_digest(check, "sha256").digest() != expected:
                raise IOError("streamed archive verification failed")
        temp.rename(output)
        return time.perf_counter() - finished
    finally:
        for path in (partial, film):
            if own_fifo(path):
                path.unlink()
