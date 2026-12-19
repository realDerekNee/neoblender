"""Export original render dependencies, trace on Metal and run the original compositor.

Each phase owns a fresh shared-machine lease. The only inputs to the tracer are
the export, seed and sampling budget. Never read a Cycles render in this driver.
"""

import argparse
import hashlib
import json
import os
import re

from official import asset, scripts_allowed
from run import BLENDER, ROOT, build_time, guarded

BASE = ROOT / "r4"


def run(args, key):
    source = asset(key).resolve()
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if scripts_allowed(key, source, digest):
        raise ValueError("requires a sandboxed rig")
    scratch = (BASE / args.tag / key).resolve()
    scratch.mkdir(parents=True, exist_ok=False)
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "-t",
        "6",
        "--python-exit-code",
        "1",
        "-P",
    ]
    job = dict(scene=key, blend=str(source), height=1080, out=str(scratch))
    env = dict(
        os.environ, NB_MATERIAL_NODES="1", NB_PACK_IMAGES="1", NB_LARGE_ATLAS="1"
    )
    if args.action == "trace":
        snapshot = (BASE / args.source / key).resolve()
        cmd = [
            "target/release/examples/instanced",
            str(snapshot),
            str(args.spp),
            str(args.seed),
            str(args.repeat),
            args.tag,
        ]
    elif args.action == "capture":
        cmd += ["bench/huge/instanced.py", "--", json.dumps(job)]
    else:
        src = (BASE / args.source / key).resolve()
        result = json.loads((src / "result.json").read_text())
        job.update(
            source=str(src),
            spp=result["spp"],
            count=len(result["ms"]),
            width=result["width"],
            height=result["height"],
        )
        cmd += ["bench/huge/composite.py", "--", json.dumps(job)]
    try:
        stats = guarded(cmd, scratch, watch_compiler=True, child_env=env, timeout=1500)
        rows = [
            json.loads(line[7:])
            for line in (scratch / "run.log").read_text().splitlines()
            if line.startswith("RESULT ")
        ]
        if len(rows) != 1:
            raise RuntimeError("no valid result")
        info = dict(**rows[0], **stats, sha256=digest, args=vars(args), key=key)
        if args.action == "trace":
            info.update(build_time(info["intervals"]))
            for i in range(args.repeat):
                (snapshot / f"{args.tag}-{i}.film").rename(scratch / f"{i}.film")
        (scratch / "result.json").write_text(
            json.dumps(info, indent=2, allow_nan=False)
        )
        print(
            key,
            {k: v for k, v in info.items() if k not in ("intervals", "notes", "args")},
            flush=True,
        )
    except Exception:
        if (scratch / "run.log").exists():
            print((scratch / "run.log").read_text()[-1100:], flush=True)
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["capture", "trace", "compose"])
    ap.add_argument("tag")
    ap.add_argument("keys", nargs="+", choices=("spring", "junk"))
    ap.add_argument("--source", default="capture")
    ap.add_argument("--spp", type=int, default=32)
    ap.add_argument("--seed", type=int, default=17431)
    ap.add_argument("--repeat", type=int, default=1)
    args = ap.parse_args()
    if not all(re.fullmatch("[a-zA-Z0-9-]+", x) for x in (args.tag, args.source)):
        ap.error("invalid tag")
    for key in args.keys:
        run(args, key)
