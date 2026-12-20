"""Run the same fixed 96 spp film in bounded FIFO slots, then losslessly join it."""

import json
import math
from pathlib import Path
import subprocess
import sys
sys.path.append("bench/integrated")
import time

from locked import locked
from stills import BLENDER, digest

CONTROL = Path(__file__).with_name("film_control.py")
PARTS = [(0, 40), (40, 86), (86, 133), (133, 181)]


def validate(parts):
    """Require contiguous measured frames from exactly one control and one source."""
    pos = 0
    times = []
    for p in parts:
        if p["first"] != pos or p["stop"] - pos != len(p["times"]) or not p["times"]:
            raise ValueError("missing or repeated frames")
        if not p["device"] or p["spp"] != 96:
            raise ValueError("missing GPU or wrong control")
        for k in ("device", "blender", "input_sha256", "script_sha256", "head", "source"):
            if not p[k] or p[k] != parts[0][k]:
                raise ValueError(f"inconsistent film control: {k}")
        if not all(math.isfinite(v) and v > 0 for v in [*p["times"], p["seconds"], p["render"]]):
            raise ValueError("invalid measurement")
        if not math.isclose(sum(p["times"]), p["render"]) or p["seconds"] < p["render"]:
            raise ValueError("inconsistent render time")
        times.extend(p["times"])
        pos = p["stop"]
    if pos != 181:
        raise ValueError("incomplete delivery")
    return times


def stem(a, b):
    return f"cycles96-{a:03d}-{b-1:03d}"


def segment(out, src, a, b):
    path = out / (stem(a, b) + ".json")
    scene = src / "film.blend"
    meta = {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "script_sha256": digest(CONTROL),
        "input_sha256": digest(scene),
    }
    if path.exists():
        raise FileExistsError(path)
    cmd = [BLENDER, "-b", "--factory-startup", "-Y", scene, "--python-exit-code", "1",
           "-P", CONTROL, "--", out, "96", str(a), str(b)]
    job = locked(cmd, capture_output=True, text=True)
    path.with_suffix(".log").write_text(job.stdout + job.stderr)
    job.check_returncode()
    (row,) = [json.loads(s[9:]) for s in job.stdout.splitlines() if s.startswith("FILMJSON ")]
    if (row["first"], row["stop"]) != (a, b) or len(row["times"]) != b - a:
        raise ValueError("unexpected frames")
    row.update(meta, movie_sha256=digest(row["movie"]))
    path.write_text(json.dumps(row, indent=2))
    print(path.name, row["seconds"], flush=True)


def mux(folder):
    # Measure only the mux command. This process is a child of the FIFO guard.
    start = time.perf_counter()
    subprocess.run(["ffmpeg", "-loglevel", "error", "-n", "-f", "concat", "-safe", "1",
                    "-i", folder / "segments.txt", "-c", "copy", "-movflags", "+faststart",
                    folder / "cycles96.mp4"], check=True)
    print(time.perf_counter() - start)


def frame_hashes(movie):
    job = locked(["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", movie, "-an",
                  "-pix_fmt", "rgb24", "-fps_mode", "passthrough", "-f", "framehash", "-"],
                 capture_output=True, text=True)
    job.check_returncode()
    return [s.split(",")[-1].strip() for s in job.stdout.splitlines() if s and not s.startswith("#")]


def join(out):
    from phone import psnr, reference, rgb

    rows = [json.loads((out / (stem(a, b) + ".json")).read_text()) for a, b in PARTS]
    times = validate(rows)
    files = []
    for r in rows:
        name = Path(r["movie"])
        if name.parent != out or digest(name) != r["movie_sha256"]:
            raise ValueError("changed segment")
        files.append(f"file '{name.name}'\n")
    (out / "segments.txt").write_text("".join(files))
    job = locked([sys.executable, __file__, "--mux", out], capture_output=True, text=True)
    (out / "mux.log").write_text(job.stderr + job.stdout)
    job.check_returncode()
    mux_seconds = float(job.stdout.strip())
    movie = out / "cycles96.mp4"
    expected = [value for p in rows for value in frame_hashes(p["movie"])]
    actual = frame_hashes(movie)
    if len(actual) != 181 or expected != actual or not (0 < mux_seconds < math.inf):
        raise ValueError("invalid lossless join")
    (out / "cycles96-frames.sha256").write_text("\n".join(actual) + "\n")
    row = dict(rows[0], first=0, stop=181, times=times, seconds=sum(r["seconds"] for r in rows) + mux_seconds,
               render=sum(times), segments=[r["seconds"] for r in rows], mux_seconds=mux_seconds,
               movie=str(movie), movie_sha256=digest(movie),
               psnr90=psnr(rgb(out / "cycles96-090.png"), rgb(reference)))
    (out / "cycles96.json").write_text(json.dumps(row, indent=2))
    print("Cycles 96", row["seconds"], row["psnr90"])


if __name__ == "__main__":
    if sys.argv[1] == "--mux":
        mux(Path(sys.argv[2]))
    else:
        from phone import out, src

        if sys.argv[2] == "join":
            join(out)
        else:
            segment(out, src, *PARTS[int(sys.argv[2])])
