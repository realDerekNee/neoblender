"""Independent Cycles quality anchors for a first-frame comparison. Hold the GPU lease."""
import argparse
import os
from pathlib import Path
import runpy
import time

driver = runpy.run_path(str(Path(__file__).with_name("run.py")))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", choices=("classroom", "monster"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--height", type=int, default=360, choices=(180, 360))
    parser.add_argument("--tag", choices=("cycles", "refA", "refB"), required=True)
    args = parser.parse_args()
    src = Path("target/scenes", driver["SCENES"][args.scene] + ".blend").resolve(strict=True)
    folder = args.folder.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    os.environ.update(OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="1")
    ref = args.tag != "cycles"
    job = dict(name=args.scene, out=str(folder), height=args.height, tag=args.tag, runs=1, ref=ref,
               seed={"cycles": 42, "refA": 18041, "refB": 39953}[args.tag],
               spp=512 if ref else 4, chunks=1, parts=1, part=0)
    log = folder / (args.tag + ".log")
    start = time.time_ns()
    row, _ = driver["launch"](driver["blender"](src, "cycles", job), log, start)
    if not row["device"] or row["denoise"] == ref or row["seeds"] != [job["seed"]]:
        raise ValueError("unexpected Cycles settings")
    driver["record"](log.with_suffix(".json"), row, job)


if __name__ == "__main__":
    main()
