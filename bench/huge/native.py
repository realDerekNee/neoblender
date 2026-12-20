"""Export original render dependencies, trace on Metal and run the original compositor.

A shared-machine lease protects each phase or trace/compose pair. Tracing
uses only the export, seed and sampling budget. Never read a Cycles render.
"""

import argparse
import copy
import hashlib
import json
import os
import re
import sysconfig
import time
from contextlib import nullcontext
from pathlib import Path

import shared_film
import snapshot_cache
from official import asset, scripts_allowed
from run import BLENDER, ROOT, build_time, gpu_lease, guarded

BASE = ROOT / "r4"


def run(args, key, lease=None, *, film_fd=None):
    if args.action == "paired":
        trace, post = copy.copy(args), copy.copy(args)
        trace.action = "trace"
        post.action, post.tag, post.source = "compose", "c" + args.tag, args.tag
        with gpu_lease() if lease is None else nullcontext(lease) as lock:
            if getattr(args, "shared_film", False):
                with shared_film.allocate(BASE / args.source / key, args.repeat) as fd:
                    run(trace, key, lock, film_fd=fd)
                    run(post, key, lock, film_fd=fd)
            else:
                run(trace, key, lock)
                run(post, key, lock)
        return
    sealing = getattr(args, "seal", False)
    if args.action == "reopen" and lease is None:
        with gpu_lease() as lock:
            return run(args, key, lock)
    start = time.perf_counter()
    source = asset(key).resolve()
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if scripts_allowed(key, source, digest):
        raise ValueError("requires a sandboxed rig")
    scratch = (BASE / args.tag / key).resolve()
    scratch.mkdir(parents=True, exist_ok=False)
    if args.action == "reopen":
        base = BASE / args.source / key
        previous = json.loads((base / "result.json").read_text())
        if previous["key"] != key or not snapshot_cache.reopen(
            base, scratch, previous, digest, snapshot_cache.producer(BLENDER)
        ):
            raise ValueError("snapshot changed or unsealed, use a new full capture")
        result = {
            "key": key,
            "sha256": digest,
            "args": vars(args),
            "hit": True,
            "seconds": time.perf_counter() - start,
            "stats": previous["stats"],
            "lock": previous["lock"],
            "streams": len(previous["sealed"]["streams"]),
        }
        (scratch / "result.json").write_text(json.dumps(result, indent=2))
        print("REOPEN", result, flush=True)
        return
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "-t",
        "0"
        if args.action == "compose" and getattr(args, "auto_threads", False)
        else "6",
        "--python-exit-code",
        "1",
        "-P",
    ]
    job = {"scene": key, "blend": str(source), "height": 1080, "out": str(scratch)}
    if args.action in ("capture", "update"):
        job["edits"] = getattr(args, "edits", None)
        job["seal"] = sealing
        job["bulk_mesh"] = getattr(args, "bulk_mesh", False)
        job["pillow"] = sysconfig.get_paths()["purelib"]
        if args.action == "update" or args.source != "capture":
            base = (BASE / args.source / key).resolve()
            meta = json.loads((base / "result.json").read_text())
            if meta["args"]["action"] != "capture" or meta["key"] != key:
                raise ValueError("need completed source capture")
            if args.action == "update" and (
                meta["sha256"] != digest
                or meta["args"].get("edits")
                or not job["edits"]
            ):
                raise ValueError(
                    "update requires an unchanged base blend and explicit edits"
                )
            job.update(base=str(base), incremental=args.action == "update")
    env = dict(
        os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1"
    )
    # The original .blend already supplies both limits. Explicitly honor
    # them in project comparisons regardless of the general product preset.
    env.setdefault("NB_CLAMP_INDIRECT", "1")
    env.pop("NB_INSTANCED_PROFILE", None)
    env.pop("NB_INSTANCED_MIN_SPP", None)
    env.pop("NB_FILM_FD", None)
    env.pop("NB_FRAME_UPDATES", None)
    take = getattr(args, "take", None)
    if take:
        if (
            key != "spring"
            or args.action not in ("trace", "compose")
            or args.replay
            or not re.fullmatch("[a-zA-Z0-9-]+", take)
        ):
            raise ValueError("invalid animated job")
        folder = (ROOT / "takes" / take).resolve()
        packet = json.loads((folder / "result.json").read_text())
        if len(packet["rows"]) != args.repeat:
            raise ValueError("wrong number of frames")
        if args.action == "trace":
            if args.source != packet["source"]:
                raise ValueError("mismatched animation snapshot")
            env["NB_FRAME_UPDATES"] = str(folder)
        else:
            job["frames"] = [row["frame"] for row in packet["rows"]]
    extra = {} if film_fd is None else {"pass_fds": (film_fd,)}
    if args.action == "trace":
        if film_fd is not None:
            env["NB_FILM_FD"] = str(film_fd)
        if getattr(args, "min_spp", None) is not None:
            env["NB_INSTANCED_MIN_SPP"] = str(args.min_spp)
        if args.replay:
            env["NB_INSTANCED_PROFILE"] = "1"
        snapshot = (BASE / args.source / key).resolve()
        cmd = [
            str(
                Path(os.environ.get("CARGO_TARGET_DIR", "target"))
                / "release/examples/instanced"
            ),
            str(snapshot),
            str(args.spp),
            str(args.seed),
            str(args.repeat),
            args.tag,
        ]
    elif args.action in ("capture", "update"):
        cmd += ["bench/huge/instanced.py", "--", json.dumps(job)]
    else:
        src = (BASE / args.source / key).resolve()
        result = json.loads((src / "result.json").read_text())
        if result["args"].get("take") != take:
            raise ValueError("compositor take differs from trace")
        if bool(result.get("shared_film")) != (film_fd is not None):
            raise ValueError("shared film only exists during the paired invocation")
        if film_fd is not None:
            job["film_fd"] = film_fd
        job.update(
            compositor=getattr(args, "compositor", "project"),
            auto_threads=getattr(args, "auto_threads", False),
            source=str(src),
            spp=result["spp"],
            count=len(result["ms"]),
            width=result["width"],
            height=result["height"],
        )
        cmd += ["bench/huge/composite.py", "--", json.dumps(job)]
    try:
        stats = guarded(
            cmd,
            scratch,
            watch_compiler=True,
            child_env=env,
            timeout=1500,
            lease=lease,
            **extra,
        )
        rows = [
            json.loads(line[7:])
            for line in (scratch / "run.log").read_text().splitlines()
            if line.startswith("RESULT ")
        ]
        if len(rows) != 1:
            raise RuntimeError("no valid result")
        info = dict(**rows[0], **stats, sha256=digest, args=vars(args), key=key)
        if sealing:
            before = time.perf_counter()
            info["sealed"] = snapshot_cache.seal(
                scratch, digest, snapshot_cache.producer(BLENDER), info["external"]
            )
            info["seal_seconds"] = time.perf_counter() - before
        if args.action == "trace":
            info.update(build_time(info["intervals"]))
            if bool(info.get("shared_film")) != (film_fd is not None):
                raise ValueError("film transport mismatch")
            for i in range(args.repeat if film_fd is None else 0):
                (snapshot / f"{args.tag}-{i}.film").rename(scratch / f"{i}.film")
        (scratch / "result.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        print(
            key,
            {
                k: v
                for k, v in info.items()
                if k
                not in ("intervals", "notes", "args", "replay", "sealed", "external")
            },
            flush=True,
        )
    except Exception:
        if (scratch / "run.log").exists():
            print((scratch / "run.log").read_text()[-1100:], flush=True)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=["capture", "trace", "compose", "update", "paired", "reopen"]
    )
    ap.add_argument("tag")
    ap.add_argument("keys", nargs="+", choices=("spring", "junk"))
    ap.add_argument("--source", default="capture")
    ap.add_argument(
        "--seal",
        action="store_true",
        help="also prepare and time a verified snapshot for later reopening",
    )
    ap.add_argument(
        "--edits",
        type=json.loads,
        help="JSON with lens, lights, static mesh locations or scalar material edits",
    )
    ap.add_argument(
        "--compositor",
        choices=("project", "gpu"),
        default="project",
        help="use the original compositor, or opt into a separate GPU/FULL measurement",
    )
    ap.add_argument(
        "--shared-film",
        action="store_true",
        help="send Metal passes directly to paired compositor",
    )
    ap.add_argument("--bulk-mesh", action="store_true")
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument(
        "--min-spp",
        type=int,
        help="enable full-frame coverage sampling with this floor and --spp as the ceiling",
    )
    ap.add_argument(
        "--auto-threads",
        action="store_true",
        help="use Blender default CPU scheduling for the original compositor",
    )
    ap.add_argument("--seed", type=int, default=17431)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--replay", action="store_true", help="diagnostic only, no scoring")
    args = ap.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9-]+", x) for x in (args.tag, args.source)):
        ap.error("invalid tag")
    if args.seal and (
        args.action != "capture" or args.source != "capture" or args.edits
    ):
        ap.error("--seal requires an unedited full capture")
    if args.compositor != "project" and args.action not in ("paired", "compose"):
        ap.error("--compositor requires paired or compose")
    if args.shared_film and args.action != "paired":
        ap.error("--shared-film requires paired")
    if args.replay and (args.action != "trace" or args.spp != 1 or args.repeat != 1):
        ap.error("ray replay needs trace --spp 1 --repeat 1")
    if args.edits and args.action not in ("capture", "update"):
        ap.error("apply changes to a capture first")
    for key in args.keys:
        run(args, key)
