"""Mac-only benchmark guard. Run from this worktree or set NB_BENCH_LOCK."""

import json
import os
import select
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

LOCK = Path(os.getenv("NB_BENCH_LOCK", "../../.gpu-bench.lock")).resolve()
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
                    fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME,
                )
                queue.control([event], 0, 0)
                if os.fstat(current.fileno()).st_nlink:
                    queue.control(None, 1, 5.0)
                return
        except FileNotFoundError:
            # A process without the shared lock may still be using the GPU.
            time.sleep(0.25)
            return
        except OSError:
            pass
    time.sleep(1.5)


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
            "NB_ADAPTIVE",
            "NB_ADAPTIVE_MIN",
            "NB_DENOISER",
            "NB_WAVEFRONT",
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
    last = None
    while True:
        busy = competing()
        if (
            not busy
            and subprocess.run(["shlock", "-f", LOCK, "-p", str(os.getpid())], check=False).returncode == 0
        ):
            try:
                counters = {}
                if not competing(counters=counters):
                    print("clear / shlock", os.getpid(), time.strftime("%FT%T"), file=sys.stderr, flush=True)
                    with subprocess.Popen(
                        args, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
                    ) as job:
                        collisions = []
                        while True:
                            try:
                                data, diagnostics = job.communicate(timeout=0.45)
                                break
                            except subprocess.TimeoutExpired as exc:
                                if b"GPU path tracer unavailable" in (exc.stderr or b""):
                                    job.terminate()
                                    _, diagnostics = job.communicate()
                                    print("DISCARD GPU fallback", diagnostics[-500:], file=sys.stderr)
                                    return 75
                                collisions.extend(competing(job, counters))
                        if "GPU path tracer unavailable" in diagnostics:
                            print("DISCARD GPU fallback", diagnostics[-500:], file=sys.stderr)
                            return 75
                        sys.stderr.write(diagnostics)
                        collisions.extend(competing(job, counters))
                        if collisions:
                            print("DISCARD collision", collisions[:4], file=sys.stderr)
                            return 75
                        sys.stdout.write(data)
                        return job.returncode
            finally:
                if LOCK.read_text().strip() == str(os.getpid()):
                    LOCK.unlink()
        if last != busy:
            print("waiting", busy, file=sys.stderr, flush=True)
            last = busy
        wait_for_slot()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
