"""GPU sessions enter through the workspace FIFO. Check its PID and inode throughout."""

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
SCRIPT = REPORT / "tools/gpu_lock.py"
sys.path.insert(0, str(ROOT / "bench/core"))
import quiet
from studio_idle import Monitor

workers = Monitor()


def locked(args, **kwargs):
    # Join the FIFO before polling for competing jobs. Otherwise a busy
    # machine can keep this client from ever registering its turn.
    quiet.ALLOWED.update({"production", "volume_frames", "volume_ir"})
    owner = os.getenv("INTEGRATED_LOCK_OWNER")
    if owner:
        return subprocess.run([sys.executable, HERE, "--batch-child", owner, *args], check=False, **kwargs)
    if not SCRIPT.is_file():
        raise FileNotFoundError(f"workspace FIFO unavailable: {SCRIPT}")
    env = kwargs.get("env", os.environ)
    if env is None:
        env = os.environ
    if any(env.get(key) for key in ("GPU_LOCK_FILE", "GPU_QUEUE_DIR", "GPU_LOCK_OLD_SCRIPTS")):
        raise ValueError("queue test overrides cannot be used for integration measurements")
    return subprocess.run(
        [sys.executable, SCRIPT, "run", "--", sys.executable, HERE, "--inside", *args],
        check=False,
        **kwargs,
    )


def competitors(job, counters):
    # The video CLI pipes frames to its own FFmpeg process. Its cost belongs
    # to this run. Another encoder invalidates the entire measurement.
    busy = workers.screen(quiet.competing(job, counters), running=True)
    if not busy:
        return []
    pairs = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid="], text=True)
    parents = dict(x.split() for x in pairs.splitlines())
    return [(p, name) for p, name in busy if not (name == "ffmpeg" and parents.get(p) == str(job.pid))]


def inside(args, owner=None):
    if owner is None:
        owner = str(os.getppid())
    else:
        # A parent batch may group several short measurements under one FIFO ticket.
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
            try:
                fp.seek(0)
                return fp.read().strip() == owner.encode() and os.path.samestat(
                    os.fstat(fp.fileno()), LOCK.stat()
                )
            except FileNotFoundError:
                return False

        if not owns():
            raise RuntimeError("the FIFO owner must hold the shared lock")
        # Age of the public PID file excludes queue wait and includes earlier
        # children of the same batch. Never renew the budget for each child.
        age = max(0.0, time.time() - os.fstat(fp.fileno()).st_mtime)
        deadline = time.monotonic() + quiet.MAX_JOB_SECONDS - age
        # A round may have less time left than the ticket. A cutoff can
        # only shorten the shared time limit, never extend or reset it.
        if cutoff := os.getenv("INTEGRATED_STOP_AT"):
            deadline = min(deadline, time.monotonic() + float(cutoff) - time.time())
        if time.monotonic() >= deadline:
            print("DISCARD expired GPU slot", file=sys.stderr)
            return 76
        counters = {}
        busy = workers.screen(quiet.competing(counters=counters))
        if busy:
            print("Discard: other processes", busy, file=sys.stderr)
            return 75
        print(time.strftime("%FT%T"), "lock", owner, Path(args[0]).name, "NB_PHYSICS_REFERENCE", os.getenv("NB_PHYSICS_REFERENCE", "0"), file=sys.stderr, flush=True)
        if os.environ.get("NB_BENCH_MEASURE_LAUNCH") == "1":
            os.environ["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        with subprocess.Popen(
            args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            # Production measurements can inherit an editing shell. Override
            # both spellings through the primary flag only in the child.
            env=dict(os.environ, NB_BENCH_STOP_ON_RESET="1", NB_STILL_EXACT_GUIDES="0"),
            start_new_session=True,
        ) as job:
            collisions = set()
            try:
                while True:
                    try:
                        data, err = job.communicate(timeout=0.65)
                        break
                    except subprocess.TimeoutExpired:
                        collisions.update(competitors(job, counters))
                        if not owns() or time.monotonic() >= deadline:
                            print("DISCARD lost or expired GPU slot", file=sys.stderr)
                            return 76
            finally:
                if job.poll() is None:
                    quiet.stop_child(job, group=True)
            collisions.update(competitors(job, counters))
            sys.stdout.write(data)
            sys.stderr.write(err)
            reason = quiet.discard_reason(err) or quiet.discard_reason(data)
            print(time.strftime("%FT%T"), "end", owner, job.returncode, file=sys.stderr)
            if not owns() or time.monotonic() >= deadline:
                print("DISCARD lost or expired GPU slot", file=sys.stderr)
                return 76
            if collisions or reason:
                print("DISCARD", collisions, reason, file=sys.stderr)
                # A launched render has consumed its trial. Only a preflight
                # refusal (75) may be polled by the same ticket.
                return 76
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

    # An audit override silently discards a saved clamp and glossy depth.
    if "--profile" in sys.argv and sys.argv[sys.argv.index("--profile") + 1] == "audit":
        os.environ["NB_PHYSICS_REFERENCE"] = "1"
    else:
        run.require_scene_transport(os.environ)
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
