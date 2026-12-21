"""Run a complete alternating benchmark in one FIFO turn. Publish only clean attempts."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import time


def competing(rows, group=None):
    busy = []
    for line in rows.splitlines():
        if not line.strip():
            continue
        pid, pgid, path = line.strip().split(None, 2)
        name = Path(path).name.lower()
        if int(pgid) != group and name in {
            "cargo", "rustc", "blender", "production", "gpu_bench", "instanced",
        }:
            busy.append((int(pid), name))
    return busy


def check(group=None):
    return competing(subprocess.check_output(
        ["/bin/ps", "-axww", "-o", "pid=,pgid=,comm="], text=True, timeout=5), group)


def stop(job):
    try:
        os.killpg(job.pid, signal.SIGTERM)
        time.sleep(2)
        os.killpg(job.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    job.wait(timeout=5)


def measure(queue, cmd, folder, seconds):
    start = time.monotonic()
    lock = os.stat(queue.LOCK)

    def owned():
        return (queue._holder() == os.getpid()
                and os.path.samestat(lock, os.stat(queue.LOCK)))

    info = dict(start=time.time(), owner=os.getpid(), before=check(), during=[],
                polls=0, rc=None, expired=False)
    if not info["before"] and owned():
        with (folder / "trial.log").open("w") as log:
            job = subprocess.Popen(cmd, start_new_session=True, stdout=log,
                                   stderr=subprocess.STDOUT, env=dict(
                                       os.environ, TICKET_DIR=str(folder.resolve()),
                                       NB_BENCH_STOP_ON_RESET="1"))
            info["group"] = job.pid
            try:
                while job.poll() is None:
                    if not owned() or time.monotonic() - start >= seconds:
                        info["expired"] = True
                        break
                    info["polls"] += 1
                    info["during"] = check(job.pid)
                    if info["during"]:
                        break
                    try:
                        job.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if job.poll() is None:
                    stop(job)
            info["rc"] = job.returncode
    info["after"] = check()
    info["held_s"] = time.monotonic() - start
    info["expired"] |= info["held_s"] >= seconds or not owned()
    info["collision"] = any(info[k] for k in ("before", "during", "after"))
    info["accepted"] = not (info["collision"] or info["expired"] or info["rc"] != 0)
    return info


def run(queue, name, output, command, seconds=555):
    if not 0 < seconds <= 555 or not command:
        raise ValueError("expected a command and a duration within the ten minute lease")
    output.mkdir(parents=True)
    attempt = 0
    while True:
        attempt += 1
        folder = output / f"try-{attempt}"
        folder.mkdir()
        with queue.gpu_lock(f"{name} attempt {attempt}"):
            info = measure(queue, command, folder, seconds)
        (folder / "ticket.json").write_text(json.dumps(info, indent=2))
        print(folder, info, flush=True)
        if info["accepted"]:
            (output / "accepted").symlink_to(folder.name, target_is_directory=True)
            return 0
        if info["expired"] or not info["collision"]:
            return 1
        # Release before waiting. Rejoin at the tail and restart both versions.
        time.sleep(5)
        while any(name in {"rustc", "cargo"} for _, name in check()):
            time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fifo", type=Path)
    parser.add_argument("name")
    parser.add_argument("output", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("gpu_lock", args.fifo)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    work = Path(__file__).resolve().parents[4]
    if (Path(module.LOCK) != work / ".gpu-bench.lock"
            or Path(module.QDIR) != work / ".gpu-queue"
            or os.getenv("GPU_LOCK_OLD_SCRIPTS")):
        raise ValueError("expected the shared workspace FIFO")
    raise SystemExit(run(module, args.name, args.output, args.command))
