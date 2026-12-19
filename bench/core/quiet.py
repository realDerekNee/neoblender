"""Mac-only benchmark guard. Run from this worktree or set NB_BENCH_LOCK."""

import json
import os
import subprocess
import sys
import time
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


def main(args):
    env = os.environ.copy()
    while "=" in args[0]:
        key, value = args.pop(0).split("=", 1)
        if key not in {
            "NB_DEBUG",
            "NB_RENDER_CORE",
            "NB_CORE_DI",
            "NB_CORE_GI",
            "NB_ADAPTIVE",
            "NB_ADAPTIVE_MIN",
            "NB_DENOISER",
            "NB_WAVEFRONT",
            "DENOISE",
            "REFERENCE",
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
                    with subprocess.Popen(args, env=env, stdout=subprocess.PIPE, text=True) as job:
                        collisions = []
                        while True:
                            try:
                                data = job.communicate(timeout=0.45)[0]
                                break
                            except subprocess.TimeoutExpired:
                                collisions.extend(competing(job, counters))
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
        time.sleep(1.5)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
