"""Serial 20-frame transactions. Never enter a measured section without the machine's flock."""

import os
import sys
import json
from pathlib import Path
from time import perf_counter as clock, time, strftime, sleep
import subprocess as sp
from hashlib import sha256
import fcntl
from contextlib import contextmanager

p = Path(__file__).resolve().parent
root = p.parents[2]
r = root / ".experiment/r10"
lock_path = Path("/Users/dereknee/Documents/flowith/.gpu-bench.lock")
stock = r / "original"
N = 1920 * 1080 * 4
prior = ("pavilion", "traffic", "washer")


def digest(path):
    with path.open("rb") as f:
        import hashlib

        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".stage")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def inputs(key):
    f = p.parent / "round9" if key in prior else p
    d = r.parent / "r9" / key if key in prior else r / key
    expected = read(f / "inputs.json")[key]["inputs"]
    assert all(digest(d / name) == value for name, value in expected.items())
    return d, expected


@contextmanager
def exclusive(task):
    # The other Mac job uses shlock. Publish a live PID before taking the
    # advisory lock. A flock on the old inode alone is insufficient.
    wait = clock()
    pid = os.getpid()
    print(strftime("%T"), "waiting", task, flush=True)

    def claim():
        if lock_path.exists():
            try:
                with lock_path.open("rb") as f:
                    if not f.read().strip().isdigit():
                        return False
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    return sp.run(["/usr/bin/shlock", "-f", lock_path, "-p", str(pid)]).returncode == 0
            except (BlockingIOError, FileNotFoundError):
                return False
        return sp.run(["/usr/bin/shlock", "-f", lock_path, "-p", str(pid)]).returncode == 0

    while not claim():
        sleep(1)
    with lock_path.open("r+b") as file:
        ino = os.fstat(file.fileno()).st_ino

        def ours():
            return (
                lock_path.exists()
                and lock_path.stat().st_ino == ino
                and lock_path.read_text().strip() == str(pid)
            )

        try:
            fcntl.flock(file, fcntl.LOCK_EX)
            assert ours()
            with lock_path.open("rb") as test:
                try:
                    fcntl.flock(test, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    raise RuntimeError("second descriptor unexpectedly acquired GPU lock")
            print(strftime("%T"), "locked", task, flush=True)
            meter = dict(
                task=task,
                inode=ino,
                wait=clock() - wait,
                begin=time(),
                pid=pid,
                exclusive=True,
                shlock=True,
            )
            start = clock()
            yield file.fileno(), meter
            meter.update(wall=clock() - start, end=time())
            assert ours()
        finally:
            if ours():
                lock_path.unlink()
            fcntl.flock(file, fcntl.LOCK_UN)
    print(strftime("%T"), "released", task, round(meter["wall"], 3), flush=True)


def run(fd, cmd, log, **env):
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    clean.update(NB_CACHE_DIR=str(r / "cache"))
    clean.update(env)
    print(strftime("%T"), log.name, flush=True)
    t = clock()
    with log.open("x") as err:
        proc = sp.run(cmd, env=clean, stdout=sp.PIPE, stderr=err, text=True, pass_fds=(fd,))
    elapsed = clock() - t
    lines = log.read_text(errors="replace").splitlines()
    hit = [
        x[:480]
        for x in lines
        if any(
            k in x.lower()
            for k in ("panic", "error", "hang", "duplicate source", "incomplete", "non-finite")
        )
    ]
    row = dict(code=proc.returncode, seconds=elapsed, errors=hit[-5:], file=log.name)
    if not proc.returncode:
        row["result"] = json.loads(proc.stdout)
    else:
        print(strftime("%T"), hit[-2:], flush=True)
    return row, lines


def exact(fd, d, folder, start, count, rows, tag="stock", ref=False):
    """Use the original frame interface, retaining every frame the driver confirmed."""
    dst = []
    for trial in range(12):
        first = start + len(dst)
        n = count - len(dst)
        path = folder / f"{tag}-{first:03}-{trial}"
        if ref:
            mode, spp, out = "ref", 256, path
        else:
            mode, spp, out = "raw64", 64, path.with_suffix(".rgba")
        job, lines = run(
            fd,
            [stock, d, "1920", "1080", str(spp), mode, str(first), str(n), out],
            path.with_suffix(".log"),
        )
        done = [int(x.split()[1]) for x in lines if x.startswith("frame ") and " at " in x]
        assert done == list(range(first, first + len(done)))
        if not job["code"]:
            assert job["result"]["frames"] == n == len(done)
        if not ref:
            assert (
                out.exists() and out.stat().st_size == len(done) * N
                if not job["code"]
                else not done or out.stat().st_size >= len(done) * N
            )
        timestamps = [
            float(x.split()[3].removesuffix("s")) for x in lines if x.startswith("frame ") and " at " in x
        ]
        job.update(
            first=first,
            count=n,
            finished=len(done),
            source=out.name,
            spp=spp,
            confirmed_s=timestamps[-1] if timestamps else 0.0,
        )
        rows.append(job)
        dst.extend([(out, i) for i in range(len(done))] if not ref else [out / f"{i:03}.png" for i in done])
        if len(dst) == count:
            return dst
    raise RuntimeError(f"repeated failure {d} {start}")


def pixels(source):
    path, j = source
    with path.open("rb") as f:
        f.seek(j * N)
        data = f.read(N)
        assert len(data) == N
        return data


def encode(folder, start, frames):
    assert len(frames) == 20
    path = folder / "group.mp4"
    with sp.Popen(
        [
            "ffmpeg",
            "-v",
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
            path,
        ],
        stdin=sp.PIPE,
    ) as child:
        info = []
        for i, v in enumerate(frames):
            data = pixels(v)
            info.append(dict(frame=start + i, file=v[0].name, index=v[1], sha=sha256(data).hexdigest()))
            child.stdin.write(data)
    assert child.returncode == 0
    check = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            path,
            "-vf",
            "scale=320:180",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(check) == 320 * 180 * 20
    return dict(sha=digest(path), frames=info)


def join(folder, output):
    toc = folder / "groups.txt"
    toc.write_text("".join(f"file '{i:03}/group.mp4'\n" for i in range(0, 240, 20)))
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
            toc,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output,
        ],
        check=True,
    )
    v = sp.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-i",
            output,
            "-vf",
            "scale=320:180",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    assert len(v) == 320 * 180 * 240
    previous = None
    repeated = []
    for k in range(240):
        frame = v[k * 57600 : (k + 1) * 57600]
        if previous == frame:
            repeated.append(k)
        previous = frame
    return digest(output), repeated


def transact(key, tag, handler, setup=None):
    folder = r / ("out-" + tag if setup else tag)
    folder.mkdir(exist_ok=True)
    d, files = inputs(key)
    result = p / (tag + ".json")
    assert not result.exists()
    log = dict(scene=key, tag=tag, inputs=files, stock=digest(stock), locks=[], groups=[])
    if setup:
        setup(d, folder, log)
    for i in range(0, 240, 20):
        directory = folder / f"{i:03}"
        marker = directory / "done.json"
        if marker.exists():
            data = read(marker)
            assert (
                data["inputs"] == files
                and data["stock"] == log["stock"]
                and data["group"]["encoded"]["sha"] == digest(directory / "group.mp4")
            )
            if setup:
                assert data["binary"] == log["binary"]
            log["groups"].append(data["group"])
            log["locks"].append(data["lock"])
            continue
        directory.mkdir()
        with exclusive(f"{tag}-{i:03}") as (fd, meter):
            row = dict(first=i, stock=[])
            group = handler(fd, d, directory, i, row, log)
            row["encoded"] = encode(directory, i, group)
        save(
            marker, dict(group=row, lock=meter, inputs=files, stock=log["stock"], binary=log.get("binary"))
        )
        log["groups"].append(row)
        log["locks"].append(meter)
        # RGBA is a local scratch stream, never a reusable input to another job.
        for temp in directory.glob("*.rgba"):
            temp.unlink()
    with exclusive(tag + "-join") as (_, meter):
        log["sha256"], small_repeats = join(folder, p / (tag + ".mp4"))
        raw = [v["sha"] for g in log["groups"] for v in g["encoded"]["frames"]]
        repeats = [k for k in range(1, len(raw)) if raw[k] == raw[k - 1]]
        log.update(
            raw_repeats=repeats, preview_repeats=small_repeats, publishable=not (repeats or small_repeats)
        )
    log["locks"].append(meter)
    log.update(wall=sum(x["wall"] for x in log["locks"]), wait=sum(x["wait"] for x in log["locks"]))
    log["elapsed"] = meter["end"] - log["locks"][0]["begin"] + log["locks"][0]["wait"]
    save(result, log)
    print("DONE", tag, log["wall"], log["wait"], flush=True)


def base(fd, d, directory, i, row, log):
    return exact(fd, d, directory, i, 20, row["stock"])


if __name__ == "__main__":
    for key in sys.argv[1:]:
        transact(key, key + "-64", base)
