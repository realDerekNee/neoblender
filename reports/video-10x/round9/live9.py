"""Pipeline complete 20-frame groups with flight path generation. Never read a partial frame."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess as sp
from time import perf_counter as clock, sleep
from deliver8 import bytes_per, digest, validate


def encode(folder, first, parts, origin):
    t = clock()
    movie = folder / f"{first:03}.mp4"
    args = [
        "ffmpeg",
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
    assert len(parts) == 20
    with sp.Popen(args, stdin=sp.PIPE) as child:
        for raw, j in parts:
            with raw.open("rb") as f:
                f.seek(j * bytes_per)
                buf = f.read(bytes_per)
            assert len(buf) == bytes_per
            child.stdin.write(buf)
    assert child.returncode == 0 and validate(movie, 20)
    return dict(
        start=first,
        inputs=[[f.name, i] for f, i in parts],
        sha=digest(movie),
        begin=t - origin,
        end=clock() - origin,
    )


def live(p, r, tag, gate):
    dest = p / (tag + ".mp4")
    assert gate["tag"] == tag and gate["passed"] == "True" and not dest.exists()
    files = [x for x in map(json.loads, (p / (tag + ".jsonl")).read_text().splitlines()) if not x["errors"]]
    assert len(files) == 2 and {x["frame"] for x in files} == {16, 201}
    source = r.parent / "r4/blind"
    binary = r / "transport"
    sha = digest(binary)
    mode = f"{files[0]['radius']},{files[0]['variant']}"
    assert all(
        f"{v['radius']},{v['variant']}" == mode and v["program"] == sha and v["scene"] == "blind"
        for v in files
    )
    folder = r / ("video-" + tag)
    folder.mkdir()
    log = dict(scene="blind", tag=tag, program=sha, variant=mode, attempts=[])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env.update(NB_CACHE_DIR=str(r / "cache"), NB_ANIM_TRANSPORT=mode, NB_ANIM_TRANSPORT_TIMINGS="1")
    chunks = []
    jobs = []
    start = clock()
    with ThreadPoolExecutor(max_workers=1) as worker:

        def publish():
            while (len(jobs) + 1) * 20 <= len(chunks):
                first = len(jobs) * 20
                jobs.append(worker.submit(encode, folder, first, chunks[first : first + 20], start))

        for a in range(12):
            cursor = len(chunks)
            env["NB_ANIM_SHOT_SPAN"] = f"{cursor},{240 - cursor}"
            raw = folder / f"attempt-{a}.rgba"
            stderr = raw.with_suffix(".log")
            t = clock()
            with (
                stderr.open("w") as err,
                sp.Popen(
                    [binary, source, "1920", "1080", "4", "roll", "0", "240", raw],
                    env=env,
                    stdout=sp.PIPE,
                    stderr=err,
                    text=True,
                ) as child,
            ):
                while child.poll() is None:
                    if raw.exists():
                        # Keep one frame back. A final failed process may have
                        # written a full-sized but unconfirmed last frame.
                        end = raw.stat().st_size // bytes_per - 1
                        chunks.extend((raw, i) for i in range(len(chunks) - cursor, end))
                        publish()
                    sleep(0.025)
                stdout, _ = child.communicate()
            dt = clock() - t
            lines = stderr.read_text().splitlines()
            count = raw.stat().st_size // bytes_per if raw.exists() else 0
            stats = [json.loads(s[10:]) for s in lines if s.startswith("transport ")]
            ticks = [json.loads(s[10:]) for s in lines if s.startswith("path_tick ")]
            errors = [
                s[:350]
                for s in lines
                if any(
                    k in s.lower()
                    for k in (
                        "gpu hang",
                        "panicked",
                        "fallback",
                        "render failed",
                        "transport error",
                        "command buffer",
                    )
                )
            ]
            log["attempts"].append(
                dict(
                    index=a,
                    first=cursor,
                    wall=dt,
                    code=child.returncode,
                    frames=count,
                    errors=errors,
                    stats=stats,
                    ticks=ticks,
                    injected=False,
                )
            )
            print(tag, a, cursor, count, round(dt, 4), errors[:2], flush=True)
            (folder / "partial.json").write_text(json.dumps(log))
            if not child.returncode:
                assert (
                    len(stats) == 1 and not errors and json.loads(stdout)["frames"] == count == 240 - cursor
                )
                assert raw.stat().st_size == bytes_per * count
            elif not any("kIOGPU" in s or "command buffer" in s.lower() for s in lines):
                raise RuntimeError(stderr)
            end = count - int(bool(child.returncode) and cursor + count == 240)
            chunks.extend((raw, i) for i in range(len(chunks) - cursor, end))
            publish()
            if len(chunks) == 240:
                break
        assert len(chunks) == 240 and len(jobs) == 12
        log["pre_encode"] = log["trace_wall"] = clock() - start
        log["parts"] = [j.result() for j in jobs]
    # The prior ledger sums only the nonoverlapping costs. Also retain
    # independent start/end stamps and full elapsed time for every encode.
    for part in log["parts"]:
        part["duration"] = part["end"] - part["begin"]
        part["seconds"] = max(0, part["end"] - max(part["begin"], log["trace_wall"]))
    concat = folder / "parts.txt"
    concat.write_text("".join(f"file '{x:03}.mp4'\n" for x in range(0, 240, 20)))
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
    log.update(sha256=digest(dest), wall=clock() - start)
    (p / (tag + "-video.json")).write_text(json.dumps(log) + "\n")
    print(tag, "wall", log["wall"], flush=True)
