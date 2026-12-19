"""One rolling exposure, retaining complete raw frames after errors. Encode like film.rs fine."""

from pathlib import Path
from time import perf_counter, sleep
import hashlib
import csv
import json
import os
import subprocess as sp
import sys
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[2]
work = root / ".experiment/r8"
bytes_per = 1920 * 1080 * 4
groups = 20


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(file, count):
    data = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            file,
            "-vf",
            "scale=320:180",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    small = np.frombuffer(data, "u1").reshape(count, 320 * 180).astype("f")
    d = np.abs(np.diff(small, axis=0)).mean(axis=1)
    normal = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(d, (4, 4), mode="reflect"), 9), axis=1
    )
    return bool(d.min() > 0.06 and np.all(d < np.maximum(2.0 * normal, 1.5)))


def roll(scene, label, fault="no"):
    assert fault in ("no", "retry")
    assert scene in ("classroom", "blind")
    gate = label + "-gate.csv"
    inject = fault == "retry"
    resume = "frame"
    assert label.isidentifier()
    assert resume in ("group", "frame")
    # Only run a variant whose native inputs and binary were scored.
    trials = (
        [json.loads(line) for line in (here / (label + ".jsonl")).read_text().splitlines()]
        if (here / (label + ".jsonl")).exists()
        else []
    )
    successful = [x for x in trials if not x["errors"]]
    assert {x["frame"] for x in successful} == ({16, 201} if scene == "blind" else {16, 103, 229})
    variant = str(successful[0]["radius"]) + "," + successful[0]["variant"]
    assert all(
        x["scene"] == scene
        and x["program"] == digest(work / "transport")
        and str(x["radius"]) + "," + x["variant"] == variant
        for x in successful
    )
    (item,) = csv.DictReader((here / gate).open())
    assert item["scene"] == scene and item["tag"] == label
    # An automatic fallback has a quality gate and a measured speed, with no 5x floor.
    assert item["quality" if scene == "classroom" else "passed"] == "True"
    if inject:
        label += "_retry"
    faulted = False
    directory = work / ("video-" + label)
    directory.mkdir()
    source = root / ".experiment" / ("r4" if scene == "blind" else "r2") / scene
    binary = work / "transport"
    record = dict(scene=scene, tag=label, variant=variant, program=digest(binary), attempts=[], parts=[])
    dest = here / (label + ".mp4")
    assert not dest.exists()
    start = perf_counter()
    chunks = []
    cursor = 0
    for a in range(40 if scene == "classroom" else 8):
        raw = directory / f"attempt-{a}.rgba"
        stderr = raw.with_suffix(".log")
        env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
        env.update(
            NB_CACHE_DIR=str(work / "cache"),
            NB_ANIM_TRANSPORT=variant,
            NB_ANIM_TRANSPORT_TIMINGS="1",
            NB_ANIM_SHOT_SPAN=f"{cursor},{240 - cursor}",
        )
        t = perf_counter()
        deliberate = False
        with stderr.open("w") as err:
            with sp.Popen(
                [binary, source, "1920", "1080", "4", "roll", "0", "240", raw],
                env=env,
                stderr=err,
                stdout=sp.PIPE,
                text=True,
            ) as proc:
                if inject and not faulted:
                    while proc.poll() is None:
                        if raw.exists() and raw.stat().st_size // bytes_per + cursor >= 120:
                            proc.terminate()
                            deliberate = faulted = True
                            break
                        sleep(0.012)
                stdout, _ = proc.communicate()
        dt = perf_counter() - t
        messages = stderr.read_text().splitlines()
        frames = raw.stat().st_size // bytes_per if raw.exists() else 0
        errors = [
            s[:350]
            for s in messages
            if any(
                k in s.lower()
                for k in ("gpu hang", "panicked", "fallback", "render failed", "transport error")
            )
        ]
        event = [json.loads(s[10:]) for s in messages if s.startswith("transport ")]
        info = dict(
            index=a,
            first=cursor,
            frames=frames,
            wall=dt,
            code=proc.returncode,
            errors=errors,
            stats=event,
            ticks=[json.loads(line[10:]) for line in messages if line.startswith("path_tick ")],
            injected=deliberate,
        )
        record["attempts"].append(info)
        print(a, cursor, frames, round(dt, 3), errors, flush=True)
        (directory / "partial.json").write_text(json.dumps(record))
        if proc.returncode == 0:
            assert not errors and len(event) == 1 and json.loads(stdout)["frames"] == frames == 240 - cursor
            assert raw.stat().st_size == bytes_per * frames
        elif deliberate:
            assert proc.returncode == -15 and cursor + frames == 120
        elif not any("kIOGPU" in x or "command buffer" in x.lower() for x in messages):
            raise RuntimeError(stderr)
        # Optionally resume from the first missing complete RGBA frame.
        good = frames if resume == "frame" else frames // groups * groups
        if proc.returncode and cursor + good == 240:
            good -= 1 if resume == "frame" else groups
        chunks.extend([(raw, j) for j in range(good)])
        cursor += good
        if cursor == 240:
            break
    assert len(chunks) == 240 and faulted == inject
    record["trace_wall"] = perf_counter() - start
    if scene == "classroom":
        from repair8 import check_frames

        check_frames(binary, source, directory, record, chunks, variant)
    finish(record, directory, chunks, dest, start)


def finish(record, directory, chunks, dest, start):
    label = record["tag"]
    record["pre_encode"] = perf_counter() - start
    for first in range(0, 240, groups):
        t = perf_counter()
        movie = directory / f"{first:03}.mp4"
        file, j = chunks[first]
        parts = chunks[first : first + groups]
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            "1920x1080",
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            "-preset",
            "fast",
            "-movflags",
            "+faststart",
            "-x264-params",
            "rc-lookahead=8:sync-lookahead=0",
            movie,
        ]
        with sp.Popen(cmd, stdin=sp.PIPE) as encoder:
            for name, k in parts:
                with name.open("rb") as f:
                    f.seek(k * bytes_per)
                    blob = f.read(bytes_per)
                assert len(blob) == bytes_per
                encoder.stdin.write(blob)
        assert encoder.returncode == 0 and validate(movie, groups)
        record["parts"].append(
            dict(
                start=first,
                inputs=[(a.name, b) for a, b in parts],
                raw=file.name,
                offset=j,
                seconds=perf_counter() - t,
                sha=digest(movie),
            )
        )
    concat = directory / "parts.txt"
    concat.write_text("".join(f"file '{i:03}.mp4'\n" for i in range(0, 240, groups)))
    sp.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            concat,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            dest,
        ],
        check=True,
    )
    assert validate(dest, 240)
    record.update(sha256=digest(dest), wall=perf_counter() - start)
    (here / (label + "-video.json")).write_text(json.dumps(record) + "\n")
    print("wall", record["wall"], flush=True)


if __name__ == "__main__":
    roll(*sys.argv[1:])
