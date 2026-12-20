"""Both backends run one child at a time under the other renderer lines' PID + flock protocol."""

import argparse
import ctypes as ct
import json
import math
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

from studio_queue import turn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import quiet

sys.path.pop(0)

ROOT = Path("target/huge")
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
LIMIT = 24 * 2**30
lib = ct.CDLL(None)


def footprint(pid):
    # macOS rusage_info_v4. ri_uuid (16 bytes) then 35 64-bit counters.
    x = (ct.c_uint64 * 64)()
    if lib.proc_pid_rusage(pid, 4, x):
        return None
    return max(x[9], x[30])


def compiler_bytes():
    # XPC compilation runs outside Blender. Include even other MTLCompiler
    # services conservatively, but never signal them or unrelated processes.
    out = subprocess.check_output(["ps", "-ax", "-o", "pid=,rss=,comm="], text=True)
    total = 0
    for line in out.splitlines():
        pid, rss, cmd = line.split(None, 2)
        if Path(cmd).name == "MTLCompilerService":
            x = (ct.c_uint64 * 64)()
            lib.proc_pid_rusage(int(pid), 4, x)
            total += max(x[9], int(rss) * 1024)
    return total


@contextmanager
def gpu_lease():
    """Share one lease across a short, serial multi-stage frame."""
    with turn(quiet.LOCK) as first, quiet.prepared_pid() as candidate:
        while True:
            with quiet.lease(candidate) as lock:
                if (
                    lock is not None
                    and quiet.owns(lock)
                    and first()
                    and not quiet.competing()
                ):
                    yield lock
                    return
            quiet.wait_for_slot()


def guarded(
    cmd,
    folder,
    *,
    child_env=None,
    watch_compiler=False,
    timeout=390,
    lease=None,
    pass_fds=(),
    spring_cycles=False,
    pixels_only=False,
):
    # Default Cycles can briefly retain two sets of acceleration structures.
    # Reserve over half of the 64 GiB Studio including external compilers.
    limit = (28 << 30) if spring_cycles else LIMIT
    all_limit = (30 if spring_cycles else 27) << 30
    prepare = quiet.prepared_pid() if lease is None else nullcontext()
    with turn(quiet.LOCK, borrowed=lease is not None) as first, prepare as candidate:
        while True:
            context = (
                nullcontext(lease) if lease is not None else quiet.lease(candidate)
            )
            with context as lock:
                if (
                    lock is None
                    or not quiet.owns(lock)
                    or not first()
                    or quiet.competing()
                ):
                    if lease is not None:
                        raise RuntimeError(
                            "lost shared frame lease or competing GPU work"
                        )
                else:
                    peak, started = 0, time.monotonic()
                    combined = 0
                    contention = set()
                    print(folder, "locked", os.getpid(), time.ctime(), flush=True)
                    with (
                        (folder / "run.log").open("w") as log,
                        subprocess.Popen(
                            cmd,
                            pass_fds=pass_fds,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            env=dict(
                                os.environ if child_env is None else child_env,
                                RAYON_NUM_THREADS="6",
                            ),
                        ) as child,
                    ):
                        nxt = started + 0.5
                        try:
                            while child.poll() is None:
                                n = footprint(child.pid)
                                if n is None and child.poll() is None:
                                    raise RuntimeError("memory probe unavailable")
                                peak = max(peak, n or 0)
                                if peak > limit:
                                    raise MemoryError(f"{limit >> 30} GiB guard")
                                now = time.monotonic()
                                if now > nxt:
                                    if watch_compiler:
                                        external = compiler_bytes()
                                        combined = max(combined, (n or 0) + external)
                                        with (folder / "memory.csv").open("a") as mem:
                                            print(
                                                f"{now - started:.3f},{n or 0},{external}",
                                                file=mem,
                                            )
                                        if combined > all_limit:
                                            raise MemoryError(
                                                f"{all_limit >> 30} GiB including Metal compiler"
                                            )
                                    if now - started > timeout or not quiet.owns(lock):
                                        raise RuntimeError(
                                            "timeout or lock lost, discard"
                                        )
                                    # Preserve progress on the first Metal compilation even
                                    # when another process starts. Discard contested times.
                                    contention.update(quiet.competing(child))
                                    nxt = now + 0.5
                                time.sleep(0.02)
                        finally:
                            if child.poll() is None:
                                quiet.stop_child(child)
                    contention.update(quiet.competing())
                    if (
                        child.returncode
                        or not quiet.owns(lock)
                        or (contention and not pixels_only)
                    ):
                        raise RuntimeError(
                            f"discard {child.returncode} {contention}, see {folder}/run.log"
                        )
                    return {
                        **(
                            {"untimed": True, "background": sorted(contention)}
                            if pixels_only
                            else {}
                        ),
                        "footprint": peak,
                        "compiler_inclusive_upper": combined
                        if watch_compiler
                        else None,
                        "pid": os.getpid(),
                        "lock": str(quiet.LOCK),
                        "start": time.time() - (time.monotonic() - started),
                    }
            quiet.wait_for_slot()


def build_time(intervals):
    """Union all GPU intervals, including compaction. Do not count concurrent builds twice."""
    spans = sorted(intervals)
    if not spans:
        raise ValueError("no BVH build")
    end, busy = 0, 0
    for start, stop in spans:
        if not (0 < start < stop and math.isfinite(stop)):
            raise ValueError("invalid GPU interval")
        busy += max(0, stop - max(end, start))
        end = max(end, stop)
    return {"bvh_ms": 1000 * busy, "window_ms": 1000 * (end - spans[0][0])}


def collect(job, metrics):
    folder = Path(job["dest"])
    text = (folder / "run.log").read_text(errors="replace")
    failure = quiet.discard_reason(text)
    if failure:
        raise RuntimeError(failure)
    result = json.loads(
        next(line[7:] for line in text.splitlines() if line.startswith("RESULT "))
    )
    if [(r["samples"], r["seed"], len(r["ms"])) for r in result["rows"]] != [
        tuple(e) for e in job["sweep"]
    ]:
        raise RuntimeError("incomplete render")
    if job.get("clean"):
        result.update(metrics, **job)
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        print(result["rows"], flush=True)
        return
    if job["backend"] == "cycles":
        if "Hardware Ray-Tracing: On" not in text or "Metal" not in text:
            raise RuntimeError("expected Metal RT")
        actual = list(
            map(
                int,
                re.findall(r"\| Rendered (\d+) samples in [\d.]+ seconds\s*\n", text),
            )
        )
        expected = [s for s, seed, runs in job["sweep"] for _ in range(runs)]
        if actual != expected:
            raise RuntimeError(f"wrong Cycles samples {actual} vs {expected}")
        intervals = []
        for a, b, status in re.findall(
            r"AS_INTERVAL ([\d.]+) ([\d.]+) (\d+)", text.split("RENDER ", 1)[0]
        ):
            assert status == "4" and float(b) > float(a) > 0
            intervals.append([float(a), float(b)])
        result["intervals"] = intervals
        result["trace_ms"] = [
            1000 * float(x)
            for x in re.findall(r"\|\s+Path Tracing\s+([\d.]+)\s+", text)
        ]
    result.update(build_time(result["intervals"]))
    if len(result["trace_ms"]) != sum(runs for _, _, runs in job["sweep"]):
        raise RuntimeError("missing build or trace measurement")
    if "first_footprint" in result:
        metrics["all_runs_footprint"] = metrics["footprint"]
        metrics["footprint"] = result["first_footprint"]
    result.update(metrics, **job)
    (folder / "result.json").write_text(json.dumps(result, indent=2))
    print(
        {
            k: v
            for k, v in result.items()
            if k in ["rows", "bvh_ms", "window_ms", "footprint", "metal", "prep_ms"]
        },
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("backend", choices=["cycles", "neo"])
    p.add_argument(
        "scenes",
        nargs="+",
        choices=[
            "city",
            "scan",
            "texture",
            "hair",
            "groom",
            "bundles",
            "studio",
            "night",
            "gallery",
            "marble",
        ],
    )
    p.add_argument("--sweep", default="16:41:4,128:8731:1", help="spp:seed:runs,...")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--filtered", action="store_true")
    p.add_argument("--oidn", action="store_true")
    p.add_argument(
        "--clean",
        action="store_true",
        help="timing only, no Blender debugging or probe",
    )
    args = p.parse_args()
    if (args.clean or args.oidn) and args.backend != "cycles":
        p.error("--clean and --oidn require cycles")
    if args.backend == "cycles" and args.filtered:
        p.error("--filtered requires neo")

    for scene in args.scenes:
        folder = ROOT / args.tag / scene / args.backend
        folder.mkdir(parents=True, exist_ok=False)
        job = {
            "filtered": args.filtered,
            "oidn": args.oidn,
            "clean": args.clean,
            "audit": args.audit,
            "scene": scene,
            "backend": args.backend,
            "w": args.width,
            "h": args.width * 9 // 16,
            "dest": str(folder),
            "sweep": [list(map(int, x.split(":"))) for x in args.sweep.split(",")],
        }
        if args.backend == "cycles":
            cmd = [
                BLENDER,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "8",
                *(
                    []
                    if args.clean
                    else ["--debug-cycles", "--log-level", "trace", "--log", "cycles"]
                ),
                "--python-exit-code",
                "1",
                "-P",
                "bench/huge/cycles.py",
                "--",
            ]
        else:
            cmd = ["target/release/examples/huge"]
        metrics = guarded([*cmd, json.dumps(job)], folder)
        collect(job, metrics)
        time.sleep(2)


if __name__ == "__main__":
    main()
