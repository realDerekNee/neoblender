"""Mac-only benchmark guard. Run from this worktree or set NB_BENCH_LOCK."""

import errno
import fcntl
import json
import os
import select
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path

LOCK = Path(os.getenv("NB_BENCH_LOCK", "../../.gpu-bench.lock")).resolve()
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


def wait_for_slot():
    # A render job can hand the lock to the next job within milliseconds.
    # Follow unlink/rename on the current inode rather than polling shlock
    # continuously. A timeout permits shlock's stale-owner recovery.
    if hasattr(select, "kqueue"):
        try:
            with LOCK.open("rb") as current, closing(select.kqueue()) as queue:
                event = select.kevent(
                    current.fileno(),
                    filter=select.KQ_FILTER_VNODE,
                    flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                    fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_LINK,
                )
                queue.control([event], 0, 0)
                if os.path.samestat(os.fstat(current.fileno()), LOCK.stat()):
                    return bool(queue.control(None, 1, 1.0))
                return True
        except FileNotFoundError:
            # A different core batch may still be in cooldown.
            time.sleep(0.25)
            return
        except OSError:
            pass
    time.sleep(1.5)


def departed(busy):
    # Only check the PID in an unlocked, possibly stale shlock file.
    for pid, _ in busy:
        try:
            os.getpgid(int(pid))
        except ProcessLookupError:
            continue
        except (OSError, ValueError, OverflowError):
            return False
        return False
    return True


def owns(file):
    try:
        return os.path.samestat(os.fstat(file.fileno()), LOCK.stat()) and LOCK.read_text().strip() == str(
            os.getpid()
        )
    except FileNotFoundError:
        return False


@contextmanager
def prepared_pid():
    """Prepare a private locked inode. The shared name is untouched until lease()."""
    pid = str(os.getpid())
    # Publishing only after locking prevents a second process from ever
    # seeing an empty PID file. Never open an existing lock for writing.
    local = Path("target") if Path("target").is_dir() else Path(".")
    with tempfile.NamedTemporaryFile(prefix=".bench-", dir=local) as file:
        file.write((pid + "\n").encode())
        file.flush()
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield file


@contextmanager
def lease(file=None, *, wait=False):
    """Reserve the renderer-core turn, then acquire the actual shared GPU lease.

    All drivers, including independent subprocesses of the physics audit,
    share the same sidecar. No other line needs to read or lock it.
    """
    path = LOCK.with_name(".renderer-core-" + LOCK.name.lstrip(".") + ".turn")
    with path.open("a+b") as turn:
        try:
            fcntl.flock(turn, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
            return
        turn.seek(0)
        previous = turn.readlines()
        now = time.monotonic_ns()
        if previous:
            last = previous[-1].split()
            # An interrupted writer or machine restart cannot certify that
            # the previous owner has already waited 30 seconds.
            if len(last) != 4 or not all(x.isdigit() for x in last) or int(last[1]) > now:
                turn.write(f"\n0 {now} {time.time_ns()} 0\n".encode())
                yield None
                return
            if now - int(last[1]) < COOLDOWN_NS:
                yield None
                return
        acquired = None
        try:
            # Once eligible, wait on the public name with a single local
            # waiter. Never hold the public lock during this wait. Some
            # shlock-compatible owners keep a private hardlink alive.
            while True:
                with _publish(file) as held:
                    if held is not None:
                        acquired = time.monotonic_ns()
                        turn.write(b"active\n")
                        turn.flush()
                    if held is not None or not wait:
                        yield held
                        return
                wait_for_slot()
        finally:
            # _publish has already removed our public PID. Record every
            # release, including an aborted preflight or discarded render.
            if acquired is not None:
                turn.write(f"{acquired} {time.monotonic_ns()} {time.time_ns()} {os.getpid()}\n".encode())
                turn.flush()


@contextmanager
def _publish(file=None):
    """Publish the locked PID atomically. A waiter can reuse its private file between attempts."""
    if file is None:
        with prepared_pid() as candidate, _publish(candidate) as holder:
            yield holder
        return
    pid = str(os.getpid())
    try:
        os.link(file.name, LOCK)
    except OSError as err:
        if err.errno not in (errno.EEXIST, errno.EXDEV):
            raise
        # Across filesystems and for stale PID files use native shlock.
        # Respect an advisory-only holder as well.
        if LOCK.exists():
            try:
                with LOCK.open("rb") as owner:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    value = owner.read().strip()
                    if not value.isdigit() or not departed([(value, "")]):
                        yield None
                        return
            except (BlockingIOError, FileNotFoundError):
                yield None
                return
        if subprocess.run(["shlock", "-f", LOCK, "-p", pid], check=False).returncode:
            yield None
            return
        with LOCK.open("rb") as new:
            fcntl.flock(new, fcntl.LOCK_EX)
            try:
                yield new if owns(new) else None
            finally:
                if owns(new):
                    LOCK.unlink()
        return
    try:
        yield file
    finally:
        if owns(file):
            LOCK.unlink()


def discard_reason(stderr, test_binary=False):
    # A reset can discard another process's work. Do not accept timings
    # from a victim just because the renderer returned a successful exit.
    if "IOGPUCommandBufferCallbackError" in stderr or "MTLCommandBufferErrorDomain" in stderr:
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


def main(args, *, worker_nice=0):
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
    if Path(args[0]).name not in ALLOWED and not Path(args[0]).name.startswith("neoblender_render-"):
        raise ValueError("expected a benchmark binary")
    test_binary = Path(args[0]).name.startswith("neoblender_render-")
    if worker_nice:
        if type(worker_nice) is not int or not 1 <= worker_nice <= 19:
            raise ValueError("only lower the priority of a validated worker")
        args = ["/usr/bin/nice", "-n", str(worker_nice), *args]
    # Safety investigations must not repeat an incident to get a valid time.
    # 76 is intentionally distinct from 75 (retry an uncontended job).
    stop_on_reset = env.get("NB_BENCH_STOP_ON_RESET") == "1"
    deadline_s = max(1, int(env.get("NB_BENCH_TIMEOUT_S", "300")))
    with prepared_pid() as candidate:
        return run_guarded(args, env, test_binary, stop_on_reset, deadline_s, candidate)


@contextmanager
def wait_for_lease(candidate=None):
    # The shared lock is the arbiter. Active processes from other lines
    # (including encoders and resident servers) are not a reason to block.
    while True:
        with lease(candidate, wait=True) as holder:
            if holder is not None and owns(holder):
                yield holder
                return
        wait_for_slot()


def run_guarded(args, env, test_binary, stop_on_reset, deadline_s, candidate):
    with wait_for_lease(candidate) as holder:
        deadline = time.monotonic() + min(MAX_JOB_SECONDS, max(1, deadline_s))
        print(
            "clear / flock + PID",
            os.getpid(),
            time.strftime("%FT%T"),
            file=sys.stderr,
            flush=True,
        )
        if env.get("NB_BENCH_MEASURE_LAUNCH") == "1":
            env["NB_BENCH_LAUNCH_NS"] = str(time.time_ns())
        with subprocess.Popen(
            args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
        ) as job:
            while True:
                try:
                    data, diagnostics = job.communicate(timeout=0.45)
                    break
                except subprocess.TimeoutExpired as exc:
                    reason = discard_reason(
                        (exc.stderr or b"").decode(errors="replace"), test_binary
                    )
                    lost = not owns(holder)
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
                    if reason == "GPU fallback" or lost or expired:
                        _, diagnostics = stop_child(job, group=True)
                        print(
                            "DISCARD",
                            reason or ("lock changed" if lost else "child timeout"),
                            diagnostics[-500:],
                            file=sys.stderr,
                        )
                        return 124 if expired else 75
            reason = discard_reason(diagnostics, test_binary) or discard_reason(data, test_binary)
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
            if not owns(holder):
                print("DISCARD lost lock", file=sys.stderr)
                return 75
            sys.stdout.write(data)
            return job.returncode


@contextmanager
def guarded_turn(candidate):
    """Publish and preflight one shared lease. No child may outlive it."""
    last = None
    busy = competing()
    while True:
        if not busy:
            with lease(candidate) as holder:
                counters = {}
                if holder is not None and not competing(counters=counters) and owns(holder):
                    yield holder, counters
                    return
        if last != busy:
            print("waiting", busy, file=sys.stderr, flush=True)
            last = busy
        busy = [] if wait_for_slot() and departed(busy) else competing()


def run_locked(args, env, test_binary, stop_on_reset, deadline_s, holder, counters):
    """Guard one process. Repeat callers must repeat the full preflight."""
    if not owns(holder) or competing(counters=counters):
        print("DISCARD collision or lost lock before launch", file=sys.stderr)
        return 75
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
