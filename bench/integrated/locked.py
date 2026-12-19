"""GPU sessions start via the shared shlock script. Check its PID and inode throughout."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
WORK = ROOT.parents[1]
LOCK = WORK / ".gpu-bench.lock"
REPORT = WORK / "neoblender-renderer"
SCRIPT = REPORT / "tools/gpu-lock.sh"
sys.path.insert(0, str(ROOT / "bench/core"))
import quiet


def locked(args, **kwargs):
    # Wait outside the lock for a gap, so we don't occupy it while polling.
    quiet.ALLOWED.update({"production", "volume_frames", "volume_ir"})
    owner = os.getenv("INTEGRATED_LOCK_OWNER")
    if owner:
        return subprocess.run([sys.executable, HERE, "--batch-child", owner, *args], check=False, **kwargs)
    while quiet.competing():
        quiet.wait_for_slot()
    res = subprocess.run([SCRIPT, sys.executable, HERE, "--inside", *args], check=False, **kwargs)
    return res


def competitors(job, counters):
    # The video CLI pipes frames to its own FFmpeg process. Its cost belongs
    # to this run. Another encoder invalidates the entire measurement.
    busy = quiet.competing(job, counters)
    if not busy:
        return []
    pairs = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid="], text=True)
    parents = dict(x.split() for x in pairs.splitlines())
    return [(p, name) for p, name in busy if not (name == "ffmpeg" and parents.get(p) == str(job.pid))]


def inside(args, owner=None):
    if owner is None:
        owner = str(os.getppid())
    else:
        # A parent batch may group several short measurements under gpu-lock.sh.
        # Never trust a PID just because it is in the environment.
        links = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid="], text=True)
        parents = dict(line.split() for line in links.splitlines())
        child = str(os.getppid())
        while child != owner and child in parents and child not in ("0", "1"):
            child = parents[child]
        if child != owner or child in ("0", "1"):
            raise RuntimeError("GPU lock owner is not an ancestor")
    quiet.ALLOWED.update({"production", "volume_frames", "volume_ir"})
    with LOCK.open("rb") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def owns():
            return (
                LOCK.exists()
                and os.path.samestat(os.fstat(fp.fileno()), LOCK.stat())
                and LOCK.read_text().strip() == owner
            )

        if not owns():
            raise RuntimeError("gpu-lock.sh must be the parent and own the shared lock")
        counters = {}
        busy = quiet.competing(counters=counters)
        if busy:
            print("Discard: other processes", busy, file=sys.stderr)
            return 75
        print(time.strftime("%FT%T"), "lock", owner, Path(args[0]).name, "NB_PHYSICS_REFERENCE", os.getenv("NB_PHYSICS_REFERENCE", "0"), file=sys.stderr, flush=True)
        if os.environ.get("NB_BENCH_MEASURE_LAUNCH") == "1":
            os.environ["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as job:
            collisions = set()
            while True:
                try:
                    data, err = job.communicate(timeout=0.65)
                    break
                except subprocess.TimeoutExpired:
                    collisions.update(competitors(job, counters))
                    if not owns():
                        quiet.stop_child(job)
                        raise RuntimeError("lost GPU lock")
            collisions.update(competitors(job, counters))
            sys.stdout.write(data)
            sys.stderr.write(err)
            reason = quiet.discard_reason(err) or quiet.discard_reason(data)
            print(time.strftime("%FT%T"), "end", owner, job.returncode, file=sys.stderr)
            if not owns() or collisions or reason:
                print("DISCARD", collisions, reason, file=sys.stderr)
                return 76 if reason else 75
            return job.returncode


def production():
    sys.path.insert(0, str(ROOT / "bench/production"))
    import run

    def guard(cmd):
        if cmd[0] == "target/release/examples/production":
            cmd[0] = str(ROOT / "target/intbin/production")
        result = locked(cmd, stdout=subprocess.PIPE, text=True)
        print(result.stdout)
        return result.returncode

    os.environ["NB_PHYSICS_REFERENCE"] = "1"
    quiet.main = guard
    del sys.argv[1]
    run.main()


if __name__ == "__main__":
    if sys.argv[1] == "--batch-child":
        sys.exit(inside(sys.argv[3:], sys.argv[2]))
    if sys.argv[1] == "--inside":
        sys.exit(inside(sys.argv[2:]))
    if sys.argv[1] == "production":
        production()
    else:
        sys.exit(locked(sys.argv[1:]).returncode)
