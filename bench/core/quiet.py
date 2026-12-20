"""Mac-only benchmark guard. The workspace FIFO owns the GPU lock."""

import fcntl
import json
import os
import signal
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


def shared_queue():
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
    return fifo.gpu_lock()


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
    # Safety investigations must not repeat an incident to get a valid time.
    # 76 is intentionally distinct from 75 (retry an uncontended job).
    stop_on_reset = env.get("NB_BENCH_STOP_ON_RESET") == "1"
    deadline_s = max(1, int(env.get("NB_BENCH_TIMEOUT_S", "300")))
    return run_guarded(args, env, test_binary, stop_on_reset, deadline_s)


def run_guarded(args, env, test_binary, stop_on_reset, deadline_s):
    with gpu_turn():
        # Read-only identity at batch boundaries, never poll the lock.
        identity = LOCK.stat()
        deadline = time.monotonic() + min(MAX_JOB_SECONDS, max(1, deadline_s))
        print(
            "renderer-core / FIFO",
            os.getpid(),
            time.strftime("%FT%T"),
            file=sys.stderr,
            flush=True,
        )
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
                    if reason == "GPU fallback" or expired:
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
            if not valid:
                print("DISCARD lost lock", file=sys.stderr)
                return 75
            sys.stdout.write(data)
            return job.returncode


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
