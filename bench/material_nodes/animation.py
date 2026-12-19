"""Render evaluated Blender material animation in bounded Metal batches.

The sequence directory may also be used for independent Cycles comparisons.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from demo import BLENDER, HERE
from render import BINARY, tiles


def lease():
    lock = Path(os.getenv("NB_BENCH_LOCK", "../../.gpu-bench.lock"))
    if lock.is_file() and lock.read_text().strip() == str(os.getppid()):
        return []
    return [HERE / "lock.sh"]


def evaluate(source, root, frames, height, samples, mode="capture"):
    cmd = [
        HERE / "lock.sh",
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "-t",
        "4",
        "--python-exit-code",
        "1",
        source,
        "-P",
        HERE / "external.py",
        "--",
        mode,
        root,
        str(samples),
        str(height),
        *map(str, frames),
    ]
    if not lease() or (mode == "ref" and os.environ.get("NB_UNTIMED_CPU") == "1"):
        cmd = cmd[1:]
    subprocess.run(cmd, check=True)


def render_frames(root, frames, samples, seed, probe=False):
    sizes = set()
    for frame in frames:
        d = root / f"{frame:06d}"
        spec = json.loads((d / "scene.json").read_text())
        if spec["frame"] != frame:
            raise ValueError("stale evaluated frame")
        sizes.add((spec["width"], spec["height"]))
        tiles(d, spec["tiles"])
    if len(sizes) != 1:
        raise ValueError("animation requires one frame size")
    job = dict(
        out=str(root),
        height=spec["height"],
        frames=frames,
        spp=samples,
        seed=seed,
        runs=1,
        tag="frame",
        ref=True,
        probe=probe,
    )
    env = dict(os.environ, NB_ADAPTIVE="0", NB_RENDER_CORE="1")
    env.setdefault("NB_COMPILE_NODES", "0")
    if probe:
        env["NB_DUMP_AOV"] = str((root / "probe").resolve())
    with BINARY.open("rb") as stream:
        binary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    result = subprocess.run(
        [*lease(), BINARY, json.dumps(job)],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    log = result.stdout
    diagnostics = result.stderr
    if result.returncode or "Metal retry" in log + diagnostics:
        raise RuntimeError(f"frame batch failed ({result.returncode}) " + (log + diagnostics)[-2500:])
    if env.get("NB_DEBUG"):
        print(diagnostics, end="", flush=True)
    results = [json.loads(line[7:]) for line in log.splitlines() if line.startswith("RESULT ")]
    if len(results) != len(frames) or any(
        r["device"] != "metal" or r["seeds"] != [seed] or r["denoiser"] != "none" for r in results
    ):
        raise RuntimeError("missing frame, wrong seed or device")
    for frame, r in zip(frames, results):
        r.update(spp=samples, compilation=env["NB_COMPILE_NODES"], binary_sha256=binary_hash)
        (root / f"{frame:06d}" / "render.json").write_text(json.dumps(r))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--seed", type=int, default=117)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--keep", type=Path)
    p.add_argument("--reference", action="store_true")
    a = p.parse_args()
    if a.last < a.first or a.first < 0 or not 1 <= a.batch <= 16 or min(a.fps, a.samples, a.height) <= 0:
        p.error("invalid frame, size, fps, sample count or batch")
    if not a.source.is_file() or a.output.exists() or not shutil.which("ffmpeg"):
        p.error("need an input file, an unused output filename and ffmpeg")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    if a.keep:
        a.keep.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=Path("target")) as work:
        stage = Path(work)
        for start in range(a.first, a.last + 1, a.batch):
            frames = list(range(start, min(a.last + 1, start + a.batch)))
            with tempfile.TemporaryDirectory(dir=stage) as batch:
                root = a.keep or Path(batch)
                if a.reference:
                    evaluate(a.source, root, frames, a.height, a.samples, "ref")
                evaluate(a.source, root, frames, a.height, a.samples)
                render_frames(root, frames, a.samples, a.seed, a.reference)
                for i in frames:
                    shutil.copyfile(root / f"{i:06d}" / "frame.png", stage / f"{i:06d}.png")
        subprocess.run(
            [
                *lease(),
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-framerate",
                str(a.fps),
                "-start_number",
                str(a.first),
                "-i",
                stage / "%06d.png",
                "-frames:v",
                str(a.last - a.first + 1),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-movflags",
                "+faststart",
                a.output,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
