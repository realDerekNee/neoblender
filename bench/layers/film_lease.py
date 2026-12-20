"""Serialize layer jobs locally, then contend for the shared lease using core's protocol."""
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("NB_BENCH_LOCK", str(ROOT.parent.parent/".gpu-bench.lock"))
sys.path.insert(0, str(ROOT/"bench/core"))
from quiet import LOCK, lease, prepared_pid, wait_for_slot


def remaining(stamp):
    try:
        return max(0., stamp.stat().st_mtime + 31. - time.time())
    except FileNotFoundError:
        return 0.


def run_locked(command):
    """Forward signals to the job and wait for exit before releasing the lock."""
    proc = subprocess.Popen(command)
    def forward(sig, _):
        if proc.poll() is None:
            proc.send_signal(sig)
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, forward)
    try:
        return proc.wait()
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait()


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def earlier(directory, ticket):
    for path in directory.iterdir():
        if path.name >= ticket.name or not re.fullmatch(r"[0-9]{20}-[0-9]+", path.name):
            continue
        try:
            info = json.loads(path.read_text())
            if alive(int(info["pid"])) and alive(int(info.get("waiter", info["pid"]))):
                return True
        except FileNotFoundError:
            continue
        except (ValueError, KeyError, TypeError):
            if alive(int(path.name.split("-")[1])):
                return True
    return False


@contextmanager
def queue_slot(command):
    """Use the shared FIFO convention. An earlier ticket always goes first."""
    pid = os.getpid()
    queue = LOCK.parent / ".gpu-queue"
    temp = queue / ".tmp"
    temp.mkdir(parents=True, exist_ok=True)
    now = time.time_ns()
    dest = queue / f"{now:020d}-{pid}"
    tmp = temp / dest.name
    label = "render-layers/" + Path(command[0]).name
    if len(command) > 1 and command[1].endswith(".py"):
        label += " " + Path(command[1]).name
    tmp.write_text(json.dumps(dict(pid=pid, waiter=pid, cwd=str(ROOT), cmd=label, since=now/1e9)))
    tmp.rename(dest)
    try:
        while earlier(queue, dest):
            time.sleep(.25)
        yield dest, label
    finally:
        dest.unlink(missing_ok=True)


def log_slot(path, event, label, elapsed):
    try:
        with (path.parent / "log.txt").open("a") as f:
            print(time.strftime("%Y-%m-%d %H:%M:%S"), event, ROOT.name, "pid", os.getpid(),
                  f"{elapsed:.2f}s", label, file=f)
    except OSError:
        pass


def main(command):
    if not command:
        raise ValueError("expected a command")
    local = ROOT/"target"/"layers.lock"
    local.parent.mkdir(parents=True, exist_ok=True)
    stamp = local.with_name("layers.released")
    pid = str(os.getpid())
    arrival = time.monotonic()
    while True:
        # Independent cold jobs can enter the shared FIFO in submission
        # order. Never monopolize its head while a local job runs or cools
        # down: discard that ticket and rejoin at the tail when eligible.
        time.sleep(remaining(stamp))
        with queue_slot(command) as (ticket, label):
            if not subprocess.call(["shlock", "-f", local, "-p", pid]):
                try:
                    if not remaining(stamp):
                        return take_slot(ticket, label, command, stamp, arrival)
                finally:
                    if local.exists() and local.read_text().strip() == pid:
                        local.unlink()
        while local.exists():
            try:
                if not alive(int(local.read_text().strip())):
                    break
            except (FileNotFoundError, ValueError):
                break
            time.sleep(1)


def take_slot(ticket, label, command, stamp, arrival):
    with prepared_pid() as candidate:
        entered = False
        try:
            while True:
                with lease(candidate) as owner:
                    if owner is not None:
                        entered = True
                        start = time.monotonic()
                        ticket.unlink(missing_ok=True)
                        log_slot(ticket, "take", label, start - arrival)
                        return run_locked(command)
                if LOCK.exists():
                    wait_for_slot()
        finally:
            if entered:
                stamp.touch()
                log_slot(ticket, "free", label, time.monotonic() - start)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
