"""Mac benchmark lease for short batches. Count lock time separately from queuing.

The child runs in its own process group. Stop it on deadline or loss of the
shared inode, including any encoder it launched. Leave time for clean shutdown.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import time

from locked import owns, queued_lease, renderers


def terminate_group(proc):
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=4)
    except ProcessLookupError:
        return
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=4)


class Batch:
    def __init__(self, lock, log, seconds):
        self.lock = lock
        self.log = log
        self.start = time.monotonic()
        self.limit = self.start + min(seconds, 550)

    def left(self):
        return self.limit - time.monotonic()

    def run(self, command, name, stdout=None, stderr=None, env=None):
        if self.left() < 1 or not owns(self.lock):
            raise TimeoutError('no GPU lease remaining')
        config = dict(os.environ if env is None else env)
        config['NB_BENCH_DEADLINE'] = str(self.limit)
        start = time.monotonic()
        overlap = set()
        with subprocess.Popen(command, env=config, stdout=stdout, stderr=stderr,
                              start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    if self.left() <= 0 or not owns(self.lock):
                        raise TimeoutError('GPU lease expired')
                    try:
                        proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        overlap.update(renderers(proc.pid))
            finally:
                terminate_group(proc)
                self.log(name, 'wall', round(time.monotonic() - start, 3),
                         'exit', proc.returncode, 'overlap', sorted(overlap))
        if not owns(self.lock):
            raise RuntimeError('lost GPU lease')
        return proc.returncode, overlap


@contextmanager
def lease(record, name, seconds=550):
    def log(*args):
        with Path(record).open('a') as stream:
            print(time.strftime('%Y-%m-%d %H:%M:%S'), os.getpid(), *args, file=stream)
    log('waiting', name)
    while True:
        with queued_lease() as handle:
            if handle and owns(handle):
                batch = Batch(handle, log, seconds)
                log('locked', name)
                try:
                    yield batch
                finally:
                    log('release', name, 'held', round(time.monotonic()-batch.start, 3))
                return
