"""Single-process jobs sharing the Mac's shlock and physical-footprint guard."""

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from barber_maps import verify
from run import BLENDER, ROOT, build_time, guarded

ASSETS = ROOT / "r3" / "assets"
SCENES = ("junk", "barber", "spring", "sprite", "barberbench", "shot")


def asset(key):
    if key == "shot":
        return ASSETS / "shot/11_01_A.lighting.flamenco.blend"
    if key == "barberbench":
        (f,) = list((ASSETS / "barberbench").rglob("*.blend"))
        return f
    if key == "sprite":
        candidates = list((ASSETS / "sprite").glob("*.blend"))
        if len(candidates) != 1:
            raise ValueError(candidates)
        return candidates[0]
    return ASSETS / (key + ".blend")


PINNED = {
    "shot": "44fefcaa722222900f97ddbc00586d28a5717c9ffd4d72f05b792e33cbff54f1",
    "barber": "95972b56180462cac47ec82f3a755bd9111ec18ca37a6196a319c013db994130",
    "sprite": "f59c9c88c59e8947b9f8521e6ee48e00e3481312e69a976263086fce9b258c8a",
    "junk": "33191670ef370dcaa5fa2483c7d75abc9b8ce106ecea33cd155dbfc95ff649d2",
    "spring": "90af49d119964920274b889732defc696fb53106912bd172ce6554a43ce87542",
}


def scripts_allowed(key, src, sha):
    # Only the inspected studio assets require embedded rigs and overrides.
    if key not in PINNED or sha != PINNED[key]:
        raise ValueError("Unexpected version of Blender demo")
    if key in ("sprite", "shot"):
        d = hashlib.sha256()
        for p in sorted(src.parent.rglob("*")):
            if p.is_symlink():
                raise ValueError("unexpected linked path")
            if p.is_file():
                with p.open("rb") as f:
                    d.update(
                        str(p.relative_to(src.parent)).encode()
                        + bytes(1)
                        + hashlib.file_digest(f, "sha256").digest()
                    )
        expected = {
            "sprite": "1b550502808aa3a306148e4fdca813fc84ca114c617a15d7e82baa14fc511bc3",
            "shot": "d7acb79076b9f90f533bbd3e561febcc6b6378e37a5a57a996a03f4eeaa5b28e",
        }
        if d.hexdigest() != expected[key]:
            raise ValueError(f"{key} linked files changed")
    return key in ("sprite", "barber")


def execute(args, key):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", args.tag):
        raise ValueError("use a fresh run name")
    if args.backend == "cpu-proof" and (
        args.debug or key != "shot" or args.sweep != "32:17431:1"
    ):
        raise ValueError("only one explicit CPU reference for the studio shot")
    if args.debug and args.backend in ("inspect", "nodes"):
        raise ValueError("probes need render output")
    src = asset(key)
    dest = ROOT / "r3" / args.tag / key / args.backend
    if not src.is_file():
        raise FileNotFoundError(src)
    dest.mkdir(parents=True, exist_ok=False)
    with src.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    job = dict(
        vars(args),
        scene=key,
        src=str(src.resolve()),
        dest=str(dest.resolve()),
        sha256=sha,
    )
    job["rigs"] = args.backend != "inspect" and scripts_allowed(key, src, sha)
    if key == "barber" and job["rigs"]:
        job["dependencies"] = verify(ASSETS)
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-y" if job["rigs"] else "-Y",
        "-t",
        "0" if job.get("auto_threads") else "6",
    ]
    if args.debug:
        cmd.extend(["--debug-cycles", "--log-level", "trace", "--log", "cycles"])
    if job.get("stage_trace"):
        if not args.debug:
            raise ValueError("stage traces are diagnostic")
        cmd.append("--debug-depsgraph-time")
    child_env = None
    if job["rigs"]:
        # Give both jobs independent copies of the same scene's warm kernel
        # cache. Neither the credentials nor the caches in the user's home
        # are accessible in the sandbox.
        cache = ROOT / "r3" / ("sprite-kernels" if key == "sprite" else "kernels")
        if cache.exists():
            dst = dest / ".cache/cycles/kernels"
            if any(p.is_symlink() for p in cache.rglob("*")):
                raise ValueError("linked kernel")
            shutil.copytree(cache, dst)
            job["kernel_files"] = len(list(dst.rglob("*.bin")))
        child_env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "LANG", "TMPDIR", "__CF_USER_TEXT_ENCODING", "LC_ALL")
        }
        child_env.update(
            HOME=str(dest.resolve()),
            BLENDER_USER_RESOURCES=str(dest.resolve() / "preferences"),
        )
        policy = Path("bench/huge/studio.sb")
        cmd = [
            "/usr/bin/sandbox-exec",
            "-D",
            "JOB=" + str(dest.resolve()),
            "-D",
            "ROOT=" + str(Path.cwd()),
            "-D",
            "TMP=" + str(Path(os.environ["TMPDIR"]).resolve()),
            "-f",
            str(policy),
            *cmd,
        ]
    spring = key == "spring" and args.backend == "cycles"
    if spring:
        # A default queue has no overrides at all, including inherited ones.
        child_env = dict(os.environ)
        for name in ("MAX", "GROW_PERCENT"):
            child_env.pop("CYCLES_CONCURRENT_STATES_" + name, None)
        job["queue"] = "fixed" if args.states else "default"
    if (spring and args.states) or (
        key in ("sprite", "shot") and args.backend in ("cycles", "hybrid")
    ):
        if child_env is None:
            child_env = dict(os.environ)
        job["max_states"] = args.states or 4194304
        child_env["CYCLES_CONCURRENT_STATES_MAX"] = str(job["max_states"])
        job["growth_percent"] = 0
        child_env["CYCLES_CONCURRENT_STATES_GROW_PERCENT"] = str(job["growth_percent"])
    cmd.extend(
        [
            "--python-exit-code",
            "1",
            "-P",
            str(Path("bench/huge/project.py").resolve()),
            "--",
            json.dumps(job),
        ]
    )
    stats = guarded(
        cmd,
        dest,
        child_env=child_env,
        watch_compiler=True,
        timeout=1000 if key == "sprite" else 540,
        spring_cycles=spring,
        pixels_only=bool(job.get("pixels_only")),
    )
    log = (dest / "run.log").read_text(errors="replace")
    if "Traceback (most recent call last)" in log.split("RESULT ", 1)[0]:
        raise ValueError("Embedded script failed")
    result = json.loads(
        next(s[7:] for s in log.splitlines() if s.startswith("RESULT "))
    )
    data = dict(job=job, **stats, **result)
    if args.debug:
        intervals = []
        for a, b, status in re.findall(
            r"AS_INTERVAL ([\d.]+) ([\d.]+) (\d+)", log.split("FRAME ", 1)[0]
        ):
            if status != "4":
                raise ValueError("AS build failed")
            intervals.append([float(a), float(b)])
        if not args.software_bvh:
            data.update(intervals=intervals, **build_time(intervals))
        if not args.software_bvh and "Hardware Ray-Tracing: On" not in log:
            raise ValueError("Expected Metal RT")
    (dest / "result.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    rows = result.get("rows")
    if job.get("take") and rows:
        rows = [(r["step"], r["spp"], r["seed"], r["ms"]) for r in rows]
    print(key, args.backend, stats["footprint"], rows, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument(
        "backend", choices=["inspect", "cycles", "hybrid", "cpu-proof", "nodes"]
    )
    p.add_argument("scenes", nargs="+", choices=SCENES)
    p.add_argument(
        "--auto-threads",
        action="store_true",
        help="let Blender schedule CPU work on every available core",
    )
    p.add_argument("--debug", action="store_true")
    p.add_argument("--stage-trace", action="store_true")
    p.add_argument("--compositor", choices=["project", "gpu"], default="project")
    p.add_argument("--sweep", default="32:17431:1")
    p.add_argument(
        "--strategy", choices=["build", "traverse", "compact"], default="build"
    )
    p.add_argument("--aux-passes", action="store_true")
    p.add_argument("--software-bvh", action="store_true")
    p.add_argument("--optimization", choices=["OFF", "INTERSECT", "FULL"])
    p.add_argument("--states", type=int, choices=[1048576, 2097152, 4194304])
    args = p.parse_args()
    if args.compositor == "gpu" and (args.backend != "cycles" or args.debug):
        p.error("GPU composition is a separate Cycles timing control")
    if (
        (args.states and (args.scenes != ["spring"] or args.backend != "cycles"))
        or args.optimization
        or args.software_bvh
        or args.aux_passes
    ) and args.scenes != ["shot"]:
        p.error("compiler probe options require the isolated lighting shot")
    for s in args.scenes:
        execute(args, s)
