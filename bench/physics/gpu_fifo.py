"""Join the workspace FIFO and hold the shlock lease until the direct child exits."""
import fcntl
from contextlib import closing
import tempfile
import select
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def first(queue, mine):
    for entry in sorted(queue.iterdir()):
        if entry == mine:
            return True
        if re.fullmatch(r'\d{20}-\d+', entry.name):
            try:
                info = json.loads(entry.read_text())
            except FileNotFoundError:
                continue
            except (ValueError, OSError):
                return False
            if alive(info['pid']) and alive(info['waiter']):
                return False
    return False


def workspace_lock(source):
    override = os.environ.get('NB_BENCH_LOCK')
    if override:
        return Path(override)
    # Worktrees share the existing queue above the checkout. The lease file
    # itself disappears when idle, so only look for the permanent directory.
    for parent in Path(source).resolve().parents:
        if (parent/'.gpu-queue').is_dir():
            return parent/'.gpu-bench.lock'
    return Path('/Users/dereknee/Documents/flowith-space/.gpu-bench.lock')


def run(args):
    lock = workspace_lock(__file__)
    queue = lock.parent/'.gpu-queue'
    queue.mkdir(exist_ok=True)
    pid = os.getpid()
    mine = queue/f'{time.time_ns():020d}-{pid}'
    tmp = queue/('.'+mine.name)
    tmp.write_text(json.dumps(dict(pid=pid, waiter=pid, cwd=os.getcwd(),
                                   cmd='physics/' + Path(args[0]).name, since=time.time())))
    tmp.replace(mine)
    # The Studio guard uses a locked, populated PID inode. Publish the
    # same way, but only when our FIFO ticket is first.
    candidate = tempfile.NamedTemporaryFile(dir=queue, prefix='.lease-')
    candidate.write(f'{pid}\n'.encode())
    candidate.flush()
    fcntl.flock(candidate, fcntl.LOCK_EX)
    held = None
    try:
        while not first(queue, mine):
            time.sleep(.1)
        # Once at the head, wait for the atomic unlink. A holder can keep
        # its other hard link between jobs, so watch link count changes too.
        while True:
            try:
                os.link(candidate.name, lock)
                held = os.fstat(candidate.fileno())
                # A producer with an earlier timestamp may have published
                # while we waited. Never start ahead of its live ticket.
                if first(queue, mine):
                    break
                if os.path.samestat(held, lock.stat()) and int(lock.read_text()) == pid:
                    lock.unlink()
                held = None
                while not first(queue, mine):
                    time.sleep(.1)
            except FileExistsError:
                # Match concurrent Studio jobs that reacquire within milliseconds.
                if not hasattr(select, "kqueue"):
                    time.sleep(.05)
                    continue
                try:
                    with lock.open('rb') as current, closing(select.kqueue()) as events:
                        ev = select.kevent(current.fileno(), filter=select.KQ_FILTER_VNODE,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                            fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_LINK)
                        events.control([ev], 0, 0)
                        if lock.exists() and os.path.samestat(os.fstat(current.fileno()), lock.stat()):
                            events.control(None, 1, 1)
                except FileNotFoundError:
                    pass
        mine.unlink(missing_ok=True)
        if int(lock.read_text()) != pid:
            raise RuntimeError('GPU lease owner mismatch')
        # Never release the lock while the renderer is running.
        with subprocess.Popen(args) as child:
            try:
                return child.wait()
            except BaseException:
                child.wait()
                raise
    finally:
        mine.unlink(missing_ok=True)
        if held and lock.exists() and os.path.samestat(held, lock.stat()) and int(lock.read_text()) == pid:
            lock.unlink()
        candidate.close()


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(run(sys.argv[1:]))
