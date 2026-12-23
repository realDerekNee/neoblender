"""Mac-only benchmark guard. The workspace FIFO owns the GPU lock."""

import fcntl
import re
import json
import os
import signal
import select
import shutil
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
TOOLS = ROOT / "neoblender-renderer" / "tools"
LOCK = ROOT / ".gpu-bench.lock"
COOLDOWN_NS = 30_000_000_000
# Leave time for stopping a child and releasing the public GPU lock.
MAX_JOB_SECONDS = 570
ALLOWED = {
    "gpu_bench",
    "volume_frames",
    "core_bench",
    "lightmix",
    "relight_batch",
    "sweep_full",
    "rt_compare",
    "cycles_bench",
    "neoblender",
    "Blender",
    "bvh_core",
}


# Only execute a status command for a trusted CLI explicitly configured by
# the operator. Never execute a path obtained from the process list.
def idle_daemon(cmd, pid, counters, monitoring):
    cli = os.environ.get("NB_BENCH_DAEMON")
    if not cli or cmd != str(Path(cli).resolve()):
        return False
    try:
        result = subprocess.check_output([cli, "daemon", "status", "--json"], timeout=1, text=True)
        state = json.loads(result)["daemon"]
        if (
            not state["running"]
            or not state["ready"]
            or state["busy"]
            or state["pid"] != int(pid)
            or state["idle_s"] < 1
        ):
            return False
        count = int(state["served"])
        if monitoring:
            return counters.get(pid) == count
        counters[pid] = count
        return True
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False


def competing(child=None, counters=None):
    if counters is None:
        counters = {}
    checked = set()
    # ps -o comm does not expose arguments or the caller's environment.
    procs = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid=,comm="], text=True)
    busy = []
    for row in procs.splitlines():
        pid, _ppid, cmd = row.split(None, 2)
        if child and int(pid) == child.pid:
            continue
        exe = Path(cmd).name
        if exe == "neoblender" and _ppid == "1" and idle_daemon(cmd, pid, counters, child is not None):
            checked.add(pid)
            continue
        if exe in ALLOWED | {"ffmpeg", "hb", "hyperblend", "screencapture", "ScreenCapture", "blender"} or (
            "/.worktrees/" in cmd and ("/target/" in cmd or "/neoblender-" in cmd)
        ):
            busy.append((pid, exe))
    if child is not None:
        busy.extend((p, "daemon status changed") for p in counters.keys() - checked)
    return busy


def owns(file):
    try:
        return os.path.samestat(os.fstat(file.fileno()), LOCK.stat()) and LOCK.read_text().strip() == str(
            os.getpid()
        )
    except FileNotFoundError:
        return False


def shared_queue(cmd=None):
    """Always use the team helper. Never fall back to a private lock."""
    if not (TOOLS / "gpu_lock.py").is_file():
        raise FileNotFoundError(TOOLS / "gpu_lock.py")
    sys.path.insert(0, str(TOOLS))
    try:
        import gpu_lock as fifo
    finally:
        sys.path.pop(0)
    if (
        Path(fifo.__file__).resolve() != (TOOLS / "gpu_lock.py").resolve()
        or Path(fifo.LOCK).resolve() != LOCK
        or Path(fifo.QDIR).resolve() != ROOT / ".gpu-queue"
    ):
        raise RuntimeError("unexpected GPU queue configuration")
    return fifo.gpu_lock() if cmd is None else fifo.gpu_lock(cmd=cmd)


def gpu_lock(cmd=None):
    return shared_queue() if cmd is None else shared_queue(cmd=cmd)


def turn_log():
    return LOCK.with_name(".renderer-core-" + LOCK.name.lstrip(".") + ".turn")


@contextmanager
def cancel_on_termination():
    """Let the FIFO unwind on SIGTERM, after stopping the renderer group."""
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGTERM) != signal.SIG_DFL
    ):
        yield
        return

    def cancel(signum, _frame):
        raise SystemExit(128 + signum)

    previous = signal.signal(signal.SIGTERM, cancel)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


@contextmanager
def gpu_turn():
    """Serialize only our own cooldown and receipts. One FIFO entry per batch."""
    with cancel_on_termination(), turn_log().open("a+b") as turn:
        fcntl.flock(turn, fcntl.LOCK_EX)
        turn.seek(0)
        previous = turn.readlines()
        if previous:
            last = previous[-1].split()
            now = time.monotonic_ns()
            # A restart or interrupted job requires one full cooldown.
            elapsed = (
                now - int(last[1])
                if len(last) == 4 and all(x.isdigit() for x in last)
                else 0
            )
            remaining = COOLDOWN_NS - max(0, elapsed)
            if remaining > 0:
                time.sleep(remaining / 1e9)
        acquired = None
        try:
            with shared_queue():
                acquired = time.monotonic_ns()
                turn.write(b"active\n")
                turn.flush()
                yield
        finally:
            if acquired is not None:
                turn.write(
                    f"{acquired} {time.monotonic_ns()} {time.time_ns()} {os.getpid()}\n".encode()
                )
                turn.flush()


def discard_reason(stderr, test_binary=False):
    for counts in re.findall(r"nb: ray limits traversal=(\d+) shadow=(\d+) bounce=(\d+)", stderr):
        if any(map(int, counts)):
            return "ray limit reached"
    if "Metal ray limit counter overflow" in stderr:
        return "ray limit counter overflow"
    # A reset can discard another process's work. Do not accept timings
    # from a victim just because the renderer returned a successful exit.
    if (
        "IOGPUCommandBufferCallbackError" in stderr
        or "MTLCommandBufferErrorDomain" in stderr
    ):
        return "Metal command buffer error"
    if "GPU path tracer unavailable" in stderr:
        return "GPU fallback"
    if "preserving original OIDN output" in stderr:
        return "residual filter fallback"
    if "nb: Metal retry " in stderr and not test_binary:
        return "Metal retry"
    return None


def stop_child(job, *, group=False):
    # Only send group signals to jobs we launched as session leaders.
    if not group:
        job.terminate()
    else:
        try:
            os.killpg(job.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        return job.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        if group:
            try:
                os.killpg(job.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            job.kill()
        return job.communicate(timeout=3)


@contextmanager
def render_job(args, env):
    # Popen.__exit__ may return early on Ctrl-C. Reap only our own child
    # before yielding the GPU to the next FIFO entrant.
    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as job:
        try:
            yield job
        finally:
            if job.poll() is None:
                stop_child(job)


def main(args, *, worker_nice=0, serial=False):
    env = os.environ.copy()
    while "=" in args[0]:
        key, value = args.pop(0).split("=", 1)
        if key not in {
            "NB_DEBUG",
            "NB_RENDER_CORE",
            "NB_CORE_TRACE",
            "NB_CORE_SORT",
            "NB_CORE_DI",
            "NB_CORE_GRID",
            "NB_CORE_GI",
            "NB_CORE_PACK",
            "NB_CORE_DIFFUSE",
            "NB_CORE_RELIGHT",
            "NB_CORE_AUDIT_DIR",
            "NB_ANIM_GPU_PIPELINE",
            "NB_ANIM_OVERLAP",
            "NB_OIDN_PREFILTER",
            "NB_ADAPTIVE",
            "NB_ADAPTIVE_MIN",
            "NB_DENOISER",
            "NB_WAVEFRONT",
            "NB_PROFILE_PASSES",
            "NB_CORE_DIAGNOSTICS",
            "NB_CORE_BANDS",
            "NB_CORE_PACED",
            "NB_PHYSICS_REFERENCE",
            "NB_CORE_LAYER_MEAN",
            "NB_CORE_OIDN_BATCH",
            "NB_REPLAY_OFFSET",
            "NB_CORE_FOCUS",
            "NB_CORE_AUX",
            "NB_CORE_LOBES",
            "NB_CORE_ROI",
            "NB_CORE_REFINE",
            "NB_CORE_OPAQUE_REFINE",
            "NB_CORE_SURROUND",
            "NB_CORE_EARLY_SPAN",
            "NB_CORE_GLASS_AUX",
            "NB_CORE_DIM",
            "NB_CORE_RECT",
            "NB_CORE_STABLE",
            "NB_CORE_DARK",
            "NB_BENCH_FILTER",
            "DENOISE",
            "REFERENCE",
            "REF_INDEX",
            "SEED",
            "BENCH_DEVICE",
            "NB_OIDN_DEVICE",
            "NB_OIDN_DEBUG",
            "NB_OIDN_QUALITY",
            "NB_DUMP_AOV",
            "NB_WRITE_EXR",
        }:
            raise ValueError(key)
        env[key] = value
    if Path(args[0]).name not in ALLOWED and not Path(args[0]).name.startswith(
        "neoblender_render-"
    ):
        raise ValueError("expected a benchmark binary")
    test_binary = Path(args[0]).name.startswith("neoblender_render-")
    if worker_nice != 0 or type(worker_nice) is not int:
        if type(worker_nice) is not int or not 1 <= worker_nice <= 19:
            raise ValueError("only lower the priority of a validated worker")
        args = ["/usr/bin/nice", "-n", str(worker_nice), *args]
    # Safety investigations must not repeat an incident to get a valid time.
    # 76 is intentionally distinct from 75 (retry an uncontended job).
    stop_on_reset = env.get("NB_BENCH_STOP_ON_RESET") == "1"
    deadline_s = max(1, int(env.get("NB_BENCH_TIMEOUT_S", "300")))
    # A serial caustics worker already owns a FIFO slot. Do not acquire
    # the core cooldown within that slot or enqueue another ticket.
    if serial:
        with lease() as holder:
            return run_locked(args, env, test_binary, stop_on_reset, deadline_s, holder, {})
    return run_guarded(args, env, test_binary, stop_on_reset, deadline_s)


def run_guarded(args, env, test_binary, stop_on_reset, deadline_s):
    with gpu_turn():
        # Read-only identity at batch boundaries, never poll the lock.
        identity = LOCK.stat()
        counters = {}
        if competing(counters=counters) or LOCK.read_text().strip() != str(os.getpid()):
            return 75
        deadline = time.monotonic() + min(MAX_JOB_SECONDS, max(1, deadline_s))
        print(
            "renderer-core / FIFO",
            os.getpid(),
            time.strftime("%FT%T"),
            file=sys.stderr,
            flush=True,
        )
        if env.get("NB_BENCH_MEASURE_LAUNCH") == "1":
            env["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        with subprocess.Popen(
            args,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        ) as job:
            while True:
                try:
                    data, diagnostics = job.communicate(timeout=0.45)
                    break
                except (KeyboardInterrupt, SystemExit):
                    stop_child(job, group=True)
                    raise
                except subprocess.TimeoutExpired as exc:
                    reason = discard_reason(
                        (exc.stderr or b"").decode(errors="replace"), test_binary
                    )
                    expired = time.monotonic() >= deadline
                    # A recovery run verifies the product path. Let it
                    # finish, but never publish the timing.
                    if stop_on_reset and reason:
                        _, diagnostics = stop_child(job, group=True)
                        print(
                            "DISCARD, stopping on fault",
                            reason,
                            diagnostics[-800:],
                            file=sys.stderr,
                        )
                        return 76
                    if reason == "GPU fallback" or competing(job, counters) or expired:
                        _, diagnostics = stop_child(job, group=True)
                        print(
                            "DISCARD",
                            reason or "child timeout",
                            diagnostics[-500:],
                            file=sys.stderr,
                        )
                        return 124 if expired else 75
            reason = discard_reason(diagnostics, test_binary) or discard_reason(
                data, test_binary
            )
            if reason:
                if reason == "Metal retry" and job.returncode == 0:
                    for line in data.splitlines():
                        try:
                            result = json.loads(line)
                            print(
                                "recovery completed",
                                result.get("device"),
                                result.get("spp"),
                                file=sys.stderr,
                            )
                        except (ValueError, AttributeError):
                            pass
                if reason == "Metal retry":
                    for line in diagnostics.splitlines():
                        if any(
                            key in line
                            for key in (
                                "Metal retry",
                                "Metal encoder status",
                                "Metal failure",
                            )
                        ):
                            print(line[:1024], file=sys.stderr)
                print("DISCARD", reason, diagnostics[-500:], file=sys.stderr)
                return 76 if stop_on_reset else 75
            sys.stderr.write(diagnostics)
            try:
                valid = os.path.samestat(
                    identity, LOCK.stat()
                ) and LOCK.read_text().strip() == str(os.getpid())
            except FileNotFoundError:
                valid = False
            if not valid or competing(job, counters):
                print("DISCARD lost lock", file=sys.stderr)
                return 75
            sys.stdout.write(data)
            return job.returncode


# Older volume scripts prepare before entering their local batch. The
# shared FIFO alone creates/removes the actual ticket and publishes its PID.
@contextmanager
def prepared_pid():
    yield os.getpid()


@contextmanager
def lease(candidate=None):
    with gpu_lock(), LOCK.open("rb") as holder:
        if not owns(holder):
            raise RuntimeError("FIFO ownership mismatch")
        yield holder


@contextmanager
def guarded_turn(candidate):
    with lease(candidate) as holder:
        counters = {}
        if competing(counters=counters) or not owns(holder):
            raise RuntimeError("GPU busy or ownership changed")
        yield holder, counters


def available_percent():
    """Read the kernel's available-memory estimate without generating pressure."""
    try:
        raw = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], timeout=2, text=True)
        line, = [line for line in raw.splitlines() if line.startswith("System-wide memory free percentage:")]
        return int(line.split()[-1].rstrip("%"))
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0


def run_locked(args, env, test_binary, stop_on_reset, deadline_s, holder, counters):
    """Guard one process. Repeat callers must repeat the full preflight."""
    if not owns(holder) or competing(counters=counters):
        print("DISCARD collision or lost lock before launch", file=sys.stderr)
        return 75
    # Optional continuous guard for short image batches. The caller must
    # also reserve headroom above this floor before taking a lease.
    disk_floor = int(env.get("NB_BENCH_MIN_DISK_MIB", "0")) * 2**20
    if disk_floor and shutil.disk_usage(".").free < disk_floor:
        print("DISCARD low disk space before launch", file=sys.stderr)
        return 77
    reserve = int(env.get("NB_MIN_FREE_PERCENT", "0"))
    if reserve and available_percent() < reserve + 5:
        print("DISCARD low memory before launch", file=sys.stderr)
        return 77
    last_check = time.monotonic()
    print(
        "clear / flock + PID",
        os.getpid(),
        time.strftime("%FT%T"),
        file=sys.stderr,
        flush=True,
    )
    with subprocess.Popen(
        args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    ) as job:
        collisions = []
        deadline = time.monotonic() + min(MAX_JOB_SECONDS, max(1, deadline_s))
        while True:
            try:
                data, diagnostics = job.communicate(timeout=0.45)
                break
            except subprocess.TimeoutExpired as exc:
                reason = discard_reason(
                    (exc.stderr or b"").decode(errors="replace"), test_binary
                )
                collisions.extend(competing(job, counters))
                if not owns(holder):
                    collisions.append(("lock", "changed"))
                if reserve and time.monotonic() - last_check >= 2:
                    last_check = time.monotonic()
                    if available_percent() < reserve:
                        stop_child(job)
                        print("DISCARD low memory", file=sys.stderr)
                        return 77
                expired = time.monotonic() >= deadline
                # A recovery run verifies the product path. Let it
                # finish, but never publish the timing.
                if stop_on_reset and reason:
                    _, diagnostics = stop_child(job)
                    print(
                        "DISCARD, stopping on fault",
                        reason,
                        diagnostics[-800:],
                        file=sys.stderr,
                    )
                    return 76
                if disk_floor and shutil.disk_usage(".").free < disk_floor:
                    stop_child(job)
                    print("DISCARD low disk space", file=sys.stderr)
                    return 77
                if reason == "GPU fallback" or collisions or expired:
                    _, diagnostics = stop_child(job)
                    print(
                        "DISCARD",
                        reason or collisions[:4] or "child timeout",
                        diagnostics[-500:],
                        file=sys.stderr,
                    )
                    return 124 if expired else 75
        reason = discard_reason(diagnostics, test_binary)
        if reason:
            if reason == "Metal retry" and job.returncode == 0:
                for line in data.splitlines():
                    try:
                        result = json.loads(line)
                        print(
                            "recovery completed",
                            result.get("device"),
                            result.get("spp"),
                            file=sys.stderr,
                        )
                    except (ValueError, AttributeError):
                        pass
            if reason == "Metal retry":
                for line in diagnostics.splitlines():
                    if any(
                        key in line
                        for key in ("Metal retry", "Metal encoder status", "Metal failure")
                    ):
                        print(line[:1024], file=sys.stderr)
            print("DISCARD", reason, diagnostics[-500:], file=sys.stderr)
            return 76 if stop_on_reset else 75
        sys.stderr.write(diagnostics)
        collisions.extend(competing(job, counters))
        if collisions or not owns(holder):
            print("DISCARD collision or lost lock", collisions[:4], file=sys.stderr)
            return 75
        sys.stdout.write(data)
        return job.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
