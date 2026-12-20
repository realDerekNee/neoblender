"""R6 serial runner. Authoritative shared admission and timeout stay in run.GpuRounds."""

import contextlib
import os
import subprocess
import sys
import time

import glass
import run


def stationary(pid):
    """Allow only an identically sleeping, long-lived Blender with unchanged CPU time."""
    try:
        row = subprocess.check_output(
            ["ps", "-p", str(int(pid)), "-o", "lstart=,state=,time=,pcpu=,comm="],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        *stamp, state, cpu, percent, cmd = row.split()
        if len(stamp) == 5 and state.startswith("S") and float(percent) == 0 and cmd == run.blender:
            return (" ".join(stamp), state, cpu)
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return None


@contextlib.contextmanager
def idle_filter(check=stationary):
    """Process-local wrapper. All new, unrecognized or busy processes retain the timing veto."""
    original = run.quiet.competing
    first = {pid: check(pid) for pid, name in original() if name == "Blender"}
    if first:
        time.sleep(1)
    allowed = {pid: v for pid, v in first.items() if v and check(pid) == v}
    print("stationary Blender at admission", allowed, flush=True)

    def contenders(child=None, counters=None):
        # CPU counters can advance while other lines have the GPU. Take
        # both preflight samples *after* admission to the FIFO, and veto
        # even a one-tick change between preflight and final readback.
        if child is None and allowed:
            for pid, baseline in list(allowed.items()):
                current = check(pid)
                if current and current[:2] == baseline[:2]:
                    time.sleep(0.06)
                    if check(pid) == current:
                        allowed[pid] = current
        busy = []
        for pid, name in original(child, counters):
            if pid in allowed and name == "Blender" and check(pid) == allowed[pid]:
                print("stationary Blender", pid, *allowed[pid], file=sys.stderr)
            else:
                busy.append((pid, name))
        return busy

    run.quiet.competing = contenders
    try:
        yield
    finally:
        run.quiet.competing = original


def main(specs):
    print("worker", os.getpid(), time.strftime("%FT%T"), flush=True)
    with run.serial_worker(), idle_filter():
        for spec in specs:
            print("begin", time.strftime("%FT%T"), spec, flush=True)
            glass.task(spec)
    print("done", time.strftime("%FT%T"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
