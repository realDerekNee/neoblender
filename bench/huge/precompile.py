"""Prepare full-frame Metal pipelines from existing native project manifests."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from run import ROOT, gpu_lease, guarded


def project(value):
    fields = value.split(":")
    if (
        len(fields) != 3
        or not re.fullmatch("[a-zA-Z0-9-]+", fields[0])
        or fields[1] not in ("spring", "junk")
        or not fields[2].isascii()
        or not fields[2].isdecimal()
        or not 1 <= int(fields[2]) <= 4096
    ):
        raise argparse.ArgumentTypeError("expected snapshot:scene:samples")
    return ROOT / "r4" / fields[0] / fields[1], int(fields[2])


def prepare(target, snapshot, spp):
    program = (
        Path(os.environ.get("CARGO_TARGET_DIR", "target"))
        / "release/examples/instanced"
    )
    manifest = snapshot / "native.json"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    target.mkdir(parents=True, exist_ok=False)
    with gpu_lease() as lease:
        stats = guarded(
            [str(program), "--precompile", str(snapshot), str(spp)],
            target,
            watch_compiler=True,
            lease=lease,
        )
    rows = [
        json.loads(line[7:])
        for line in (target / "run.log").read_text().splitlines()
        if line.startswith("RESULT ")
    ]
    if len(rows) != 1 or digest != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise ValueError("missing result or changed snapshot")
    result = dict(
        snapshot=str(snapshot),
        sha256=digest,
        binary=hashlib.sha256(program.read_bytes()).hexdigest(),
        spp=spp,
        archive=rows[0],
        **stats,
    )
    (target / "result.json").write_text(json.dumps(result, indent=2))
    return rows[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("projects", nargs="+", type=project)
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9-]+", args.tag):
        parser.error("invalid tag")
    folder = ROOT / "precompile" / args.tag
    folder.mkdir(parents=True, exist_ok=False)
    for i, (snapshot, spp) in enumerate(args.projects):
        result = prepare(folder / str(i), snapshot, spp)
        print(
            snapshot,
            result["status"],
            result["key"],
            result["precompile_ms"],
            flush=True,
        )


if __name__ == "__main__":
    main()
