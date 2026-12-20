"""R6 serial runner. Authoritative shared admission and timeout stay in run.GpuRounds."""

import contextlib
import hashlib
from pathlib import Path
import os
import subprocess
import sys
import time

import glass
import run


# These exact builds assert Cpu, no denoiser, and mode still. Their
# presence is recorded per trial, for screening only. Final timing runs
# do not enable this exception, even if a file has the same name.
CPU_DIAGNOSTICS = {
    "trace_raw_cycles.py": "fcc462772bbf48ddf800557b9cce0a28a2f11eb4382982321288f3987d325cd4",
    "cpu_low": "7022e5bb73b005e144ba61002bed5ef725b8f12de1c991315c7bb0ad2e8bb3ef",
    "raw_neo": "30871687022afea71dfbc404f2fc7d527903c34fb52cfb783099ec2015bf8364",
    "cpu_film": "b90f26010130b0eece6d0922cdafa812f1db0ab65a7de99c6209404fd00de90e",
    "cpu_schedule": "cc3fe9140a254d5ea8a999017841d9cfa7689836b09abe364c39d7fde7ab296d",
}


def diagnostic(pid, name):
    if os.getenv("R6_QUALITY_ONLY") != "1":
        return False
    try:
        if name == "Blender":
            argv = subprocess.check_output(
                ["ps", "-p", str(int(pid)), "-o", "command="], text=True, stderr=subprocess.DEVNULL,
            ).split()
            if "--python" not in argv:
                return False
            script = Path(argv[argv.index("--python") + 1])
            if not script.is_absolute() and str(script) == "bench/core/trace_raw_cycles.py":
                paths = subprocess.check_output(
                    ["/usr/sbin/lsof", "-a", "-p", str(int(pid)), "-d", "cwd", "-Fn"],
                    text=True, stderr=subprocess.DEVNULL,
                ).splitlines()
                dirs = [Path(line[1:]) for line in paths if line.startswith("n/")]
                if len(dirs) != 1:
                    return False
                script = dirs[0] / script
            return (script.is_absolute() and script.name == "trace_raw_cycles.py"
                    and hashlib.sha256(script.read_bytes()).hexdigest() == CPU_DIAGNOSTICS[script.name])
        if name not in {"cpu_schedule", "cpu_film", "raw_neo", "cpu_low"}:
            return False
        path = Path(subprocess.check_output(
            ["ps", "-p", str(int(pid)), "-o", "comm="], text=True,
            stderr=subprocess.DEVNULL,
        ).strip())
        return path.name == name and hashlib.sha256(path.read_bytes()).hexdigest() == CPU_DIAGNOSTICS[name]
    except (OSError, ValueError, subprocess.CalledProcessError):
        return False


def stationary(pid):
    """Read only an identically sleeping Blender. Ignore active, changed and unknown processes."""
    try:
        row = subprocess.check_output(
            ["ps", "-p", str(int(pid)), "-o", "lstart=,state=,time=,pcpu=,comm="],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
        *stamp, state, cpu, percent, cmd = row.split()
        if len(stamp) == 5 and state.startswith("S") and float(percent) <= 0.1 and cmd == run.blender:
            return (" ".join(stamp), state, cpu)
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    return None


def scheduler_tick(start, now):
    """At most one quantized CPU tick per child, never a rolling allowance."""
    if not start or not now or now[:2] != start[:2]:
        return False
    def centiseconds(stamp):
        minutes, seconds = str(stamp).split(":")
        whole, frac = seconds.split(".")
        if len(frac) != 2:
            raise ValueError(stamp)
        return int(minutes) * 6000 + int(whole) * 100 + int(frac)
    try:
        return centiseconds(now[2]) - centiseconds(start[2]) == 1
    except (ValueError, TypeError):
        return False


@contextlib.contextmanager
def idle_filter(check=stationary):
    """Process-local wrapper. All new, unrecognized or busy processes retain the timing veto."""
    original = run.quiet.competing
    first = {pid: check(pid) for pid, name in original() if name == "Blender"}
    if first:
        time.sleep(1)
    allowed = {pid: v for pid, v in first.items() if v and check(pid) == v}
    print("stationary Blender at admission", allowed, flush=True)

    reported = set()

    def contenders(child=None, counters=None):
        # CPU counters can advance while other lines have the GPU. Take
        # both preflight samples *after* admission to the FIFO. Do not
        # advance that baseline during a render, even for an idle tick.
        if child is None and allowed:
            reported.clear()
            for pid, baseline in list(allowed.items()):
                current = check(pid)
                if current and current[:2] == baseline[:2]:
                    time.sleep(0.06)
                    if check(pid) == current:
                        allowed[pid] = current
        busy = []
        tick = []
        for pid, name in original(child, counters):
            if pid not in allowed and diagnostic(pid, name):
                print("R6 CPU overlap", pid, name, file=sys.stderr)
                continue
            current = check(pid) if pid in allowed and name == "Blender" else None
            if current and current == allowed[pid]:
                print("stationary Blender", pid, *allowed[pid], file=sys.stderr)
            elif child is not None and current and scheduler_tick(allowed[pid], current):
                if pid not in reported:
                    print("sleeping Blender +0.01s CPU", pid, *current, file=sys.stderr)
                    reported.add(pid)
            elif child is not None and current and current[:2] == allowed[pid][:2]:
                tick.append((pid, name))
            else:
                busy.append((pid, name))
        if tick and not busy and run._worker is not None:
            run._worker.idle_tick = True
            print("discard stationary CPU tick, recheck before reuse", file=sys.stderr)
        return busy + tick

    run.quiet.competing = contenders
    try:
        yield
    finally:
        run.quiet.competing = original


def untimed_film(log, args, **settings):
    """Only independent, non-adaptive Cycles references. No timing rows."""
    from physics_r5 import capture

    assert set(settings) == {"NB_BENCH_TIMEOUT_S"}
    assert args[0] == run.blender and str(args[-2]).startswith(("band", "edge", "prob", "full"))
    log.parent.mkdir(parents=True, exist_ok=True)
    with run.serial_worker() as worker:
        return capture(worker, log, args)


def main(specs):
    print("worker", os.getpid(), time.strftime("%FT%T"), flush=True)
    with run.serial_worker() as batch, idle_filter():
        if specs and specs[0] == "--once":
            batch.single_round = True
            specs = specs[1:]
        for spec in specs:
            print("begin", time.strftime("%FT%T"), spec, flush=True)
            if spec == "audit6":
                from physics_r6 import render
                with run.serial_worker() as worker:
                    render(worker)
            elif spec.startswith("p6."):
                original, measured = glass.base, run.guarded
                try:
                    glass.base = original / "r6/product6"
                    if spec.startswith(("p6.borders:", "p6.band", "p6.edge", "p6.prob", "p6.full:")):
                        run.guarded = untimed_film
                    glass.task(spec[3:])
                finally:
                    glass.base, run.guarded = original, measured
            else:
                glass.task(spec)
    print("done", time.strftime("%FT%T"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
