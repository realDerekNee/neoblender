"""Queue benchmark producers before claiming the Studio's shared PID lock."""

import json
import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def alive(pid):
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def first(ticket):
    for path in sorted(ticket.parent.iterdir()):
        if path == ticket:
            return True
        if not re.fullmatch(r"\d{20}-\d+", path.name):
            continue
        try:
            other = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        except (ValueError, OSError):
            # Another producer may still be writing. Never edit its ticket.
            return False
        if alive(other.get("pid")) and alive(other.get("waiter")):
            return False
    raise RuntimeError("lost Studio GPU queue ticket")


@contextmanager
def turn(lock, borrowed=False):
    """Yield an eligibility check to repeat after the atomic lock claim."""
    queue = lock.parent / ".gpu-queue"
    if borrowed or lock.name != ".gpu-bench.lock" or not queue.is_dir():
        yield lambda: True
        return

    pid = os.getpid()
    ticket = queue / f"{time.time_ns():020d}-{pid}"
    tmp = ticket.with_name("." + ticket.name)
    info = {
        "pid": pid,
        "waiter": pid,
        "cwd": os.getcwd(),
        "cmd": "huge/" + Path(sys.argv[0]).name,
        "since": time.time(),
    }
    tmp.write_text(json.dumps(info))
    tmp.replace(ticket)
    try:
        while not first(ticket):
            time.sleep(0.1)
        yield lambda: first(ticket)
    finally:
        ticket.unlink(missing_ok=True)
