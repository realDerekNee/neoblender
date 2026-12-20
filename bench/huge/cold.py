"""Measure project load through the first frame including all Blender hosts."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sysconfig
import time
from contextlib import ExitStack
from pathlib import Path

from official import asset, scripts_allowed
from run import (
    BLENDER,
    LIMIT,
    ROOT,
    build_time,
    compiler_bytes,
    footprint,
    gpu_lease,
    quiet,
)


def measure(
    tag,
    scene,
    spp,
    seed,
    lock,
    *,
    bulk_mesh=False,
    workers=0,
    compositor="project",
    staged=False,
    precompile=False,
    parallel_post=False,
    seal=False,
    reuse_from=None,
):
    if (seal or reuse_from) and not staged:
        raise ValueError("evaluated streams require staged export")
    if reuse_from and (seal or workers or not re.fullmatch("[a-zA-Z0-9-]+", reuse_from)):
        raise ValueError("invalid restart source or worker options")
    if not 0 <= workers <= 3 or compositor not in ("project", "gpu"):
        raise ValueError("invalid first-open options")
    if parallel_post and (not staged or compositor != "project"):
        raise ValueError("parallel post requires staged project composition")
    if precompile and not staged:
        raise ValueError("program discovery needs staged export")
    if staged and not bulk_mesh:
        raise ValueError("overlap needs indexed geometry and early handoff")
    blend = asset(scene).resolve()
    with blend.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if scripts_allowed(scene, blend, sha):
        raise ValueError("only pinned demos without scripts")
    out = (ROOT / "cold" / tag / scene).resolve()
    out.mkdir(parents=True)
    exe = (
        Path(os.environ.get("CARGO_TARGET_DIR", "target"))
        / "release/examples/instanced"
    )
    with exe.open("rb") as stream:
        signature = hashlib.file_digest(stream, "sha256").hexdigest()
    job = {
        "scene": scene,
        "blend": str(blend),
        "height": 1080,
        "out": str(out),
        "pillow": sysconfig.get_paths()["purelib"],
        "spp": spp,
        "count": 1,
        "bulk_mesh": bulk_mesh,
        "early": bulk_mesh,
        "staged": staged,
        "precompile": precompile,
        "parallel_post": parallel_post,
        "seal": seal,
        "reuse_from": str((ROOT / "cold" / reuse_from / scene).resolve())
        if reuse_from
        else None,
        "workers": workers,
        "compositor": compositor,
    }
    env = dict(
        os.environ,
        NB_MATERIAL_NODES="1",
        NB_PACK_IMAGES="1",
        NB_LARGE_ATLAS="1",
        RAYON_NUM_THREADS="6",
    )
    # The original .blend already supplies both limits. Explicitly honor
    # them in project comparisons regardless of the general product preset.
    env.setdefault("NB_CLAMP_INDIRECT", "1")
    env.pop("NB_INSTANCED_PROFILE", None)
    env["NB_PROJECT_STAGED"] = "1" if staged else "0"
    env["NB_EARLY_BOOTSTRAP"] = env["NB_PROJECT_STAGED"]
    children = []
    peak = combined = 0
    busy = set()
    start = time.monotonic()
    next_check = start

    with ExitStack() as stack:

        def launch(name, args):
            log = stack.enter_context((out / name).open("x"))
            proc = stack.enter_context(
                subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT)
            )
            children.append(proc)
            return proc

        def watch():
            nonlocal peak, combined, next_check
            live = [p for p in children if p.poll() is None]
            now = time.monotonic()
            total = 0
            for p in live:
                value = footprint(p.pid)
                if value is None and p.poll() is None:
                    raise RuntimeError("lost memory measurement")
                total += value or 0
            peak = max(peak, total)
            if peak > LIMIT or now - start > 180:
                raise RuntimeError("first-frame memory or time budget")
            if now >= next_check:
                combined = max(combined, total + compiler_bytes())
                if combined > 27 << 30 or not quiet.owns(lock):
                    raise RuntimeError("compiler budget or lost lease")
                own = {p.pid for p in live}
                busy.update(
                    (pid, name)
                    for pid, name in quiet.competing()
                    if int(pid) not in own
                )
                next_check = now + 0.25
            time.sleep(0.005)

        try:
            agents = [
                launch(
                    f"worker-{lane}.log",
                    [
                        BLENDER,
                        "-b",
                        "--factory-startup",
                        "-Y",
                        "-t",
                        "3",
                        "--python-exit-code",
                        "1",
                        "-P",
                        "bench/huge/material_pool.py",
                        "--",
                        str(lane),
                        json.dumps(job),
                    ],
                )
                for lane in range(workers)
            ]
            app = launch(
                "blender.log",
                [
                    BLENDER,
                    "-b",
                    "--factory-startup",
                    "-Y",
                    "-t",
                    "6",
                    "--python-exit-code",
                    "1",
                    "-P",
                    "bench/huge/cold_blender.py",
                    "--",
                    json.dumps(job),
                ],
            )
            while not (out / ("begin" if staged else "ready")).exists():
                if any(p.poll() not in (None, 0) for p in agents):
                    raise RuntimeError("material worker failed")
                if app.poll() is not None:
                    raise RuntimeError("capture failed")
                watch()
            trace = launch(
                "metal.log", [str(exe), str(out), str(spp), str(seed), "1", "cold"]
            )
            # Charge host startup and the second project open to the first frame.
            # The new host can evaluate only the fixed graph before Metal publishes
            # all frame buffers. Every process remains in the same memory guard.
            compositor_host = app
            if parallel_post:
                compositor_host = launch(
                    "post.log",
                    [
                        BLENDER,
                        "-b",
                        "--factory-startup",
                        "-Y",
                        "-t",
                        "6",
                        "--python-exit-code",
                        "1",
                        "-P",
                        "bench/huge/composite.py",
                        "--",
                        json.dumps(job),
                    ],
                )
            while trace.poll() is None:
                if (
                    compositor_host.poll() is not None
                    or app.poll() not in (None, 0)
                    or any(p.poll() not in (None, 0) for p in agents)
                ):
                    raise RuntimeError("capture failed before first frame")
                watch()
            if trace.returncode or compositor_host.poll() is not None:
                raise RuntimeError("renderer failed or compositor exited early")
            (out / "cold-0.film").rename(out / "0.film")
            while app.poll() is None or compositor_host.poll() is None:
                watch()
            while any(p.poll() is None for p in agents):
                watch()
            if any(p.returncode for p in agents):
                raise RuntimeError("material worker failed after decoding")
            busy.update(quiet.competing())
            status = app.returncode or compositor_host.returncode
            if status or busy or not quiet.owns(lock):
                raise RuntimeError(f"discard {status} {busy}")
        finally:
            for p in reversed(children):
                if p.poll() is None:
                    quiet.stop_child(p)

    def results(name):
        return [
            json.loads(line[7:])
            for line in (out / name).read_text().splitlines()
            if line.startswith("RESULT ")
        ]

    if parallel_post:
        (capture,) = results("blender.log")
        (post,) = results("post.log")
        if post["capture_start"] != capture["started_at"]:
            raise RuntimeError("mismatched first-frame clocks")
    else:
        capture, post = results("blender.log")
    (render,) = results("metal.log")
    if render.get("staged", False) != staged:
        raise ValueError("wrong layout handshake")
    if (render["seed"], render["spp"], render["border"], render["replay"]) != (
        seed,
        spp,
        None,
        None,
    ):
        raise ValueError("unexpected trace")
    expected = ["GPU", "FULL"] if compositor == "gpu" else post["project_device"]
    if post["configured"] != expected or post["requested"] != compositor:
        raise ValueError("compositor changed")
    if not 0 < peak <= LIMIT or not 0 < combined <= 27 << 30:
        raise ValueError("missing memory measurements")
    record = {
        "job": job,
        "sha256": sha,
        "capture": capture,
        "render": render,
        "post": post,
        "first_ms": post["first_ms"],
        "footprint": peak,
        "compiler_inclusive_upper": combined,
        "lock": str(quiet.LOCK),
        "pid": os.getpid(),
        **build_time(render["intervals"]),
    }
    with exe.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != signature:
            raise ValueError("executable changed during capture")
    if seal:
        import restart

        record["seal_ms"] = restart.seal(out, job, sha, BLENDER, capture["external"])
    (out / "signature").write_text(signature)
    (out / "result.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    return record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tag")
    ap.add_argument("scene", choices=["spring", "junk"])
    ap.add_argument("spp", type=int)
    ap.add_argument("--seed", type=int, default=17431)
    ap.add_argument("--workers", type=int, choices=range(4), default=0)
    ap.add_argument("--bulk-mesh", action="store_true")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument(
        "--precompile",
        action="store_true",
        help="predict the Metal program before evaluation, verify on export",
    )
    ap.add_argument(
        "--parallel-post",
        action="store_true",
        help="open the project CPU compositor concurrently in a fresh Blender host",
    )
    ap.add_argument("--compositor", choices=("project", "gpu"), default="project")
    ap.add_argument("--seal", action="store_true", help="hash inputs after the first frame")
    ap.add_argument("--reuse-from", help="tag of an immutable sealed export")
    args = ap.parse_args()
    if not re.fullmatch("[a-zA-Z0-9-]+", args.tag) or not 1 <= args.spp <= 4096:
        ap.error("invalid tag or samples")
    with gpu_lease() as lease:
        print(args.scene, "locked", os.getpid(), time.ctime(), flush=True)
        result = measure(**vars(args), lock=lease)
    print(result["first_ms"], result["footprint"], result["compiler_inclusive_upper"])
