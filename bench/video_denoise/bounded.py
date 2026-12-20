"""Mac benchmark lease for short batches. Count lock time separately from queuing.

The child runs in its own process group. Stop it on deadline or interruption,
including any encoder it launched. Leave time for clean shutdown.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

if __package__:
    from .idle_bridge import IdleBridge
else:
    from idle_bridge import IdleBridge

# This is the workspace queue, shared with the other render teams. Never
# fall back to a local lock if the queue provider is unavailable.
sys.path.insert(0, '/Users/dereknee/Documents/flowith/neoblender-renderer/tools')


_monitor = IdleBridge()


def queue(name):
    from gpu_lock import gpu_lock
    return gpu_lock(cmd='video-denoise ' + name)


def renderers(exclude=None):
    rows = subprocess.check_output(['ps','-ax','-o','pid=,ppid=,comm='],text=True)
    processes = [line.split(None,2) for line in rows.splitlines()]
    children = {str(exclude)}
    # A batch can call sub-scripts before the renderer spawns its own
    # encoder. Exclude the complete child tree, no unrelated ffmpeg jobs.
    while True:
        size = len(children)
        children.update(pid for pid, parent, _ in processes if parent in children)
        if len(children) == size:
            break
    names = {'neoblender','hb','hyperblend','blender','Blender','gpu_bench','core_bench','ffmpeg'}
    active = {(pid, Path(command).name) for pid, _, command in processes
              if pid not in children and (Path(command).name in names or
                                           '/target/' in command and '/.worktrees/' in command)}
    log = os.getenv('VIDEO_IDLE_BRIDGE_LOG')
    if not log:
        return active
    return {(pid, name) for pid, name in active
            if name != 'Blender' or not _monitor.check(pid, log)}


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
    def __init__(self, log, seconds):
        self.log = log
        self.start = time.monotonic()
        self.limit = self.start + min(seconds, 550)

    def left(self):
        return self.limit - time.monotonic()

    def run(self, command, name, stdout=None, stderr=None, env=None):
        if self.left() < 1:
            raise TimeoutError('no GPU lease remaining')
        config = dict(os.environ if env is None else env)
        config['NB_BENCH_DEADLINE'] = str(self.limit)
        start = time.monotonic()
        overlap = set()
        with subprocess.Popen(command, env=config, stdout=stdout, stderr=stderr,
                              start_new_session=True) as proc:
            try:
                while proc.poll() is None:
                    if self.left() <= 0:
                        raise TimeoutError('GPU lease expired')
                    try:
                        proc.wait(timeout=.5)
                    except subprocess.TimeoutExpired:
                        overlap.update(renderers(proc.pid))
            finally:
                terminate_group(proc)
                self.log(name, 'wall', round(time.monotonic() - start, 3),
                         'exit', proc.returncode, 'overlap', sorted(overlap))
        return proc.returncode, overlap


@contextmanager
def lease(record, name, seconds=550):
    """One FIFO ticket per call. The render budget starts after admission."""
    def log(*args):
        if record is None:
            print(*args, file=sys.stderr, flush=True)
        else:
            with Path(record).open('a') as stream:
                print(time.strftime('%Y-%m-%d %H:%M:%S'), os.getpid(), *args, file=stream)

    log('waiting', name)
    with queue(name):
        # The bridge may have done real work while we were in the queue.
        # Start a fresh observation window only after this FIFO admission.
        _monitor.last.clear()
        batch = Batch(log, seconds)
        log('locked', name)
        try:
            yield batch
        finally:
            log('release', name, 'held', round(time.monotonic() - batch.start, 3))
