"""Serialize layer jobs locally, then contend for the shared lease using core's protocol."""
import os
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


def main(command):
    if not command:
        raise ValueError("expected a command")
    local = ROOT/"target"/"layers.lock"
    local.parent.mkdir(parents=True, exist_ok=True)
    stamp = local.with_name("layers.released")
    pid = str(os.getpid())
    while subprocess.call(["shlock", "-f", local, "-p", pid]):
        time.sleep(1)
    try:
        time.sleep(remaining(stamp))
        with prepared_pid() as candidate:
            entered = False
            try:
                while True:
                    with lease(candidate) as owner:
                        if owner is not None:
                            entered = True
                            return run_locked(command)
                    if LOCK.exists():
                        wait_for_slot()
            finally:
                if entered:
                    stamp.touch()
    finally:
        if local.exists() and local.read_text().strip() == pid:
            local.unlink()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
