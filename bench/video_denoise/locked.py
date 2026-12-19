"""Wrap one local job with the core benchmark's atomic flock + shlock lease."""
from contextlib import contextmanager
import fcntl
import os
import tempfile
from pathlib import Path
import subprocess
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from quiet import LOCK, lease, owns, wait_for_slot


@contextmanager
def queued_lease():
    """Prepare the flock before sleeping. Publish only on a vacant slot.

    Creating and flushing a fresh PID file after each wake can lose every
    handoff on a busy machine. Match quiet.lease's atomic hard link, keep
    quiet.lease for stale owners, and always check identity on release.
    """
    folder = Path('target') if Path('target').is_dir() else Path('.')
    with tempfile.NamedTemporaryFile(prefix='.video-lock-', dir=folder) as handle:
        handle.write(f'{os.getpid()}\n'.encode())
        handle.flush()
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                os.link(handle.name, LOCK)
            except FileExistsError:
                if wait_for_slot():
                    continue
                with lease() as owner:
                    if owner is not None:
                        yield owner
                        return
                continue
            except OSError:
                # A different filesystem may require the native shlock path.
                with lease() as owner:
                    yield owner
                return
            try:
                yield handle if owns(handle) else None
            finally:
                if owns(handle):
                    LOCK.unlink()
            return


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
    return {(pid,Path(command).name) for pid, _,command in processes if pid not in children and
            (Path(command).name in names or '/target/' in command and '/.worktrees/' in command)}


def main(command):
    start = time.monotonic()
    while True:
        with queued_lease() as holder:
            if holder is not None and owns(holder) and not renderers():
                print(time.strftime('%H:%M:%S'), 'locked, waited %.2fs' % (time.monotonic()-start),
                      'load', os.getloadavg()[0], file=sys.stderr, flush=True)
                t = time.monotonic()
                collisions = set()
                with subprocess.Popen(command) as child:
                    while child.poll() is None:
                        try:
                            child.wait(timeout=.45)
                        except subprocess.TimeoutExpired:
                            collisions.update(renderers(child.pid))
                            if not owns(holder):
                                collisions.add(('lock','lost'))
                print('wall %.3fs' % (time.monotonic()-t), 'overlap', sorted(collisions),
                      file=sys.stderr, flush=True)
                return child.returncode or (75 if collisions or not owns(holder) else 0)
        wait_for_slot()


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
