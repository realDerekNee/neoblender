"""Mac benchmark guard using the workspace FIFO for every GPU round."""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

# Queue and PID file are managed together by the workspace helper.
TOOLS = Path("/Users/dereknee/Documents/flowith/neoblender-renderer/tools")
sys.path.insert(0, str(TOOLS))
try:
    from gpu_lock import LOCK as QUEUE_LOCK
    from gpu_lock import gpu_lock
except ModuleNotFoundError as exc:
    if exc.name != "gpu_lock":
        raise
    # Permit offline analysis on hosts without the Mac workspace. GPU work
    # must fail before opening any file, never fall back to a private lock.
    QUEUE_LOCK = ""

    def gpu_lock(cmd=None):
        raise RuntimeError(f"Missing workspace GPU queue helper at {TOOLS}")

finally:
    sys.path.pop(0)

LOCK = Path(QUEUE_LOCK)
ALLOWED = {
    "gpu_bench",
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


@contextmanager
def lease():
    """Join the queue once. Only the shared context may release its PID."""
    with gpu_lock(), LOCK.open("rb") as holder:
        if not owns(holder):
            raise RuntimeError("GPU queue ownership changed")
        yield holder


def discard_reason(stderr, test_binary=False):
    if "GPU path tracer unavailable" in stderr:
        return "GPU fallback"
    if "preserving original OIDN output" in stderr:
        return "residual filter fallback"
    if "nb: Metal retry " in stderr and not test_binary:
        return "Metal retry"
    return None


def stop_child(job):
    # Only our direct child. Never kill a process found by the preflight.
    job.terminate()
    try:
        return job.communicate(timeout=2)
    except subprocess.TimeoutExpired:
        job.kill()
        return job.communicate()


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


def main(args):
    env = os.environ.copy()
    while "=" in args[0]:
        key, value = args.pop(0).split("=", 1)
        if key not in {
            "NB_DEBUG",
            "NB_RENDER_CORE",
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
            "NB_REPLAY_OFFSET",
            "NB_CORE_FOCUS",
            "NB_CORE_AUX",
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
    if Path(args[0]).name not in ALLOWED and not Path(args[0]).name.startswith("neoblender_render-"):
        raise ValueError("expected a benchmark binary")
    test_binary = Path(args[0]).name.startswith("neoblender_render-")
    # Safety investigations must not repeat an incident to get a valid time.
    # 76 is intentionally distinct from 75 (retry an uncontended job).
    stop_on_reset = env.get("NB_BENCH_STOP_ON_RESET") == "1"
    deadline_s = max(1, int(env.get("NB_BENCH_TIMEOUT_S", "300")))
    with lease() as holder:
        counters = {}
        busy = competing(counters=counters)
        if busy or not owns(holder):
            print("DISCARD preflight or lost lock", busy[:4], file=sys.stderr)
            return 75
        print(
            "clear / GPU queue + PID",
            os.getpid(),
            time.strftime("%FT%T"),
            file=sys.stderr,
            flush=True,
        )
        with render_job(args, env) as job:
            collisions = []
            deadline = time.monotonic() + deadline_s
            while True:
                try:
                    data, diagnostics = job.communicate(timeout=0.45)
                    break
                except subprocess.TimeoutExpired as exc:
                    reason = discard_reason((exc.stderr or b"").decode(errors="replace"), test_binary)
                    collisions.extend(competing(job, counters))
                    if not owns(holder):
                        collisions.append(("lock", "changed"))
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
                            key in line for key in ("Metal retry", "Metal encoder status", "Metal failure")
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
