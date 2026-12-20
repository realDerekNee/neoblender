"""Join the workspace FIFO and hold the shlock lease until the direct child exits."""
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


def run(args):
    lock = Path(os.environ.get('NB_BENCH_LOCK', '/Users/dereknee/Documents/flowith-space/.gpu-bench.lock'))
    queue = lock.parent/'.gpu-queue'
    queue.mkdir(exist_ok=True)
    pid = os.getpid()
    mine = queue/f'{time.time_ns():020d}-{pid}'
    tmp = queue/('.'+mine.name)
    tmp.write_text(json.dumps(dict(pid=pid, waiter=pid, cwd=os.getcwd(),
                                   cmd='physics/' + Path(args[0]).name, since=time.time())))
    tmp.replace(mine)
    held = None
    try:
        while True:
            if first(queue, mine) and not lock.exists():
                if subprocess.run(['shlock', '-f', lock, '-p', str(pid)]).returncode == 0:
                    held = lock.stat()
                    break
            time.sleep(.2)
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


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    sys.exit(run(sys.argv[1:]))
