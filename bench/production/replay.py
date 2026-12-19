"""Run identical OIDN development for both engines' separate probe buffers."""

import argparse
import json
import os
from pathlib import Path

from run import quiet

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--spp", type=int, default=32)
    p.add_argument("--seeds", type=int, choices=[1, 2], default=1)
    p.add_argument("--engine", choices=("neo", "cycles"), help="replay only one backend")
    args = p.parse_args()
    os.nice(12)
    os.environ.update(
        NB_BENCH_STOP_ON_RESET="1", RAYON_NUM_THREADS="3", NB_OIDN_DEVICE="metal", NB_BENCH_TIMEOUT_S="60"
    )
    quiet.ALLOWED.add("production")
    for folder in args.folders:
        for engine in (args.engine,) if args.engine else ("neo", "cycles"):
            data = json.loads((folder / f"{engine}_probe{args.spp}.json").read_text())
            assert data["ref"] and data["spp"] == args.spp
            for index in range(args.seeds):
                job = dict(
                    replay=True,
                    out=str(folder.resolve()),
                    engine=engine,
                    spp=args.spp,
                    index=index,
                    exposure=data["exposure"],
                )
                print(folder, engine, index, flush=True)
                for _ in range(3):
                    code = quiet.main(["target/release/examples/production", json.dumps(job)])
                    if code != 75:
                        break
                if code:
                    raise SystemExit(code)
