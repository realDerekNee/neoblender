"""Run or score one full-graph playback batch under the Studio lease."""

import argparse
import json
import os
import time
from pathlib import Path

from audit import HALVES, SEEDS
from run import gpu_lease, quiet
from wall_score import exposures, score
from wall_take import execute, pair


def batch(dest, source, binary, seed, prefix, lock):
    order = ["cycles", "neo"]
    if seed == SEEDS[1]:
        order.reverse()
    start = time.time()
    docs, times = {}, {}
    for backend in order:
        folder = dest / backend
        times[backend] = [time.time()]
        doc = execute(folder, source, binary, backend, 25, seed, 24, 8, lock)
        times[backend].append(time.time())
        exposures(folder, doc, prefix)
        docs[backend] = doc
    rows = pair(docs["cycles"], docs["neo"])
    if not quiet.owns(lock) or len(rows) != 24:
        raise RuntimeError("incomplete pair or lost lock")
    result = {
        "ok": True,
        "seed": seed,
        "order": order,
        "pid": os.getpid(),
        "start": start,
        "stop": time.time(),
        "times": times,
        "frames": rows,
    }
    (dest / "batch.json").write_text(json.dumps(result, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument(
        "--references",
        default="roll13",
        help="existing same-pose Cycles prefix in target/huge/r3",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pair", type=int, choices=SEEDS)
    mode.add_argument("--control", type=int, choices=HALVES)
    mode.add_argument("--score", action="store_true")
    args = parser.parse_args()
    folder, snapshot, binary = (
        p.resolve() for p in (args.folder, args.snapshot, args.binary)
    )
    shots = {seed: folder / f"pair{seed}" for seed in SEEDS}
    controls = {seed: folder / "refs" / str(seed) for seed in HALVES}
    with gpu_lease() as lock:
        if args.score:
            rows = score(shots, controls, args.references)
            if not quiet.owns(lock):
                raise RuntimeError("scoring lease lost")
            with (folder / "frames.json").open("x") as f:
                json.dump(rows, f, indent=2, allow_nan=False)
        elif args.control is not None:
            execute(
                controls[args.control],
                snapshot,
                binary,
                "neo",
                25,
                args.control,
                128,
                None,
                lock,
            )
        else:
            batch(shots[args.pair], snapshot, binary, args.pair, args.references, lock)


if __name__ == "__main__":
    main()
