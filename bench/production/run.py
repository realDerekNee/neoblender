"""Guarded, serial launcher. Run from repository root on macOS."""

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import quiet

SCENES = {
    "classroom": "classroom/classroom",
    "monster": "monster_under_the_bed_sss_demo_by_metin_seven",
    "flat": "flat-archiviz",
    "fur": "hair_nodes-animal_fur_examples",
}
ROOT = Path("target/production").resolve()
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("cycles", "capture", "neo"))
    p.add_argument("scenes", nargs="+", choices=list(SCENES))
    p.add_argument("--round", default="r1")
    p.add_argument("--height", type=int, default=180)
    p.add_argument("--passes", default="8,32,64,256r")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--chunks", default=1, type=int)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if not args.round.isalnum() or args.round in ("", ".", ".."):
        p.error("use an alphanumeric round name")
    if not 8 <= args.height <= 400 or not 1 <= args.runs <= 5 or not 1 <= args.chunks <= 32:
        p.error("height 8-400, 1-5 runs, 1-32 chunks required")
    os.nice(12)
    os.environ.update(
        RAYON_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        NB_RENDER_CORE="1",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="120",
    )
    quiet.ALLOWED.add("production")
    for name in args.scenes:
        src = Path("target/scenes", SCENES[name] + ".blend").resolve(strict=True)
        base = ROOT / name / args.round
        base.mkdir(parents=True, exist_ok=True)
        for band in ["scene"] if args.mode == "capture" else args.passes.split(","):
            ref = band.endswith("r")
            spp = 0 if band == "scene" else int(band.rstrip("r"))
            if (
                (args.chunks > 1 and not ref)
                or (args.mode != "capture" and not 1 <= spp <= 512)
                or args.chunks * spp > 4096
            ):
                p.error("chunk only raw references, with 1-512 samples per chunk and at most 4096 total")
            if args.height > 240 and spp > 64:
                p.error("use smaller reference chunks at high resolution on a shared desktop")
            if ref and args.chunks > 1:
                band = str(spp * args.chunks) + "r"
            job = dict(
                chunks=args.chunks,
                height=args.height,
                name=name,
                spp=spp,
                ref=ref,
                runs=1 if ref else args.runs,
                seed=117 if ref else args.seed,
                out=str(base),
                tag=args.mode + "_" + band,
            )
            log = base / (job["tag"] + ".log")
            if args.mode == "neo":
                cmd = ["target/release/examples/production", json.dumps(job)]
                if ref and args.chunks > 1:
                    os.environ["NB_DUMP_AOV"] = str(base / "sample")
                else:
                    os.environ.pop("NB_DUMP_AOV", None)
                os.environ["NB_ADAPTIVE"] = "0" if ref else "0.01"
            else:
                cmd = [
                    BLENDER,
                    "-b",
                    "--factory-startup",
                    "-Y",
                    "-t",
                    "3",
                    str(src),
                    "--python-exit-code",
                    "2",
                    "-P",
                    "bench/production/" + args.mode + ".py",
                    "--",
                    json.dumps(job),
                ]
            print(name, band, flush=True)
            for attempt in range(4):
                with log.open("w") as f, contextlib.redirect_stdout(f):
                    code = quiet.main(cmd)
                if code != 75:
                    break
                time.sleep(2)
            if code:
                print(log.read_text()[-1200:])
                raise SystemExit(code)
            rows = [json.loads(s[7:]) for s in log.read_text().splitlines() if s.startswith("RESULT ")]
            if len(rows) != 1:
                raise RuntimeError(str(log))
            print(rows[0], flush=True)
            if args.mode != "capture":
                seeds = [job["seed"] + i if ref else job["seed"] for i in range(job["runs"] * job["chunks"])]
                if rows[0].get("seeds") != seeds or len(rows[0]["ms"]) != len(seeds):
                    raise RuntimeError(f"wrong seeds or sample count: {log}")
            if args.mode == "capture":
                from PIL import Image

                for i in range(rows[0]["tiles"]):
                    if i % 16 == 0:
                        atlas = Image.open(base / f"tiles{i // 16}.png")
                    w = atlas.width // 4
                    x, y = i % 4 * w, (3 - i // 4 % 4) * w
                    atlas.crop((x, y, x + w, y + w)).save(base / f"map{i}.png")
            log.with_suffix(".json").write_text(json.dumps(dict(job, **rows[0]), indent=2))
            time.sleep(1.5)


if __name__ == "__main__":
    main()
