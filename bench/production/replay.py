"""Run identical OIDN development for both engines' separate probe buffers."""

import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np
from run import quiet


def linear_reference(record, path, engine):
    """Combine disjoint sums in linear space, preserving the original film."""
    h, w = record["height"], record["width"]
    channels = 3 if engine == "neo" else 4
    acc = np.zeros((h, w, 3), dtype=np.float64)
    for part in range(record["parts"]):
        batch = np.fromfile(path.resolve().with_suffix(f".{part}.linear"), "<f8").reshape(h, w, channels)
        acc += batch[:, :, :3] if engine == "neo" else batch[::-1, :, :3]
    acc /= record["chunks"]
    if not np.isfinite(acc).all():
        raise ValueError("invalid radiance")
    return struct.pack("<II", w, h) + acc.astype("<f4").tobytes()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--seeds", type=int, choices=[1, 2], default=1)
    p.add_argument("--engine", choices=("neo", "cycles"), help="replay only one backend")
    p.add_argument(
        "--reference", action="store_true", help="apply RGB-only OIDN once to each full raw reference"
    )
    args = p.parse_args()
    if args.reference and args.seeds != 1:
        p.error("a reference is one full average")
    os.nice(12)
    os.environ.update(
        NB_BENCH_STOP_ON_RESET="1", RAYON_NUM_THREADS="3", NB_OIDN_DEVICE="metal", NB_BENCH_TIMEOUT_S="60"
    )
    quiet.ALLOWED.add("production")
    for folder in args.folders:
        for engine in (args.engine,) if args.engine else ("neo", "cycles"):
            stem = f"{engine}_{args.spp}r" if args.reference else f"{engine}_probe{args.spp}"
            path = folder / f"{stem}.json"
            data = json.loads(path.read_text())
            if not data["ref"] or data["spp"] * (data["chunks"] if args.reference else 1) != args.spp:
                raise ValueError(path)
            if args.reference:
                raw = linear_reference(data, path, engine)
                with path.with_suffix(".aov").open("xb") as f:
                    f.write(raw)
                del raw
            for index in range(args.seeds):
                job = dict(
                    replay=True,
                    rgb_reference=args.reference,
                    out=str(folder.resolve()),
                    engine=engine,
                    spp=args.spp,
                    index=index,
                    exposure=data["exposure"],
                )
                print(folder, engine, index, flush=True)
                try:
                    for _ in range(3):
                        code = quiet.main(["target/release/examples/production", json.dumps(job)])
                        if code != 75:
                            break
                    if code:
                        raise SystemExit(code)
                finally:
                    if args.reference:
                        path.with_suffix(".aov").unlink()
