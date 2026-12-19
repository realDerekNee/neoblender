"""Resume the one user-interrupted GOP. Unchanged renderer, encoder, probes and quality criteria."""

from common12 import b, p, r
from single12 import measure
import run12
import audit11
import json
import numpy as np
import subprocess as sp

k = "cloister"
d = r / k
tag = k + "-64"
root = r / ("deliver-" + tag) / "ordinary"
folder = r / (k + "-ref256")
record = p / (k + "-sessions.json")


def decoded_checks(movie):
    # Pre-interruption group checks are in the signed image receipts. The
    # streaming full-shot raw check was volatile. Recheck both *decoded* movies.
    def frames():
        with sp.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "2",
                "-i",
                movie,
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ],
            stdout=sp.PIPE,
        ) as pipe:
            for _ in range(240):
                yield np.frombuffer(pipe.stdout.read(1920 * 1080 * 3), "u1").reshape(1080, 1920, 3)
            assert pipe.stdout.read(1) == b""
        assert pipe.returncode == 0

    orig = audit11.rgb
    try:
        audit11.rgb = lambda x: x
        return audit11.inspect_sources(frames())
    finally:
        audit11.rgb = orig


def resume(sessions):
    # Actual start, after-release timestamp and original lock inode.
    events = [json.loads(x) for x in (p / "handoffs.jsonl").read_text().splitlines()]
    _, _, start, end = events[:4]
    assert start["task"] == end["task"] == "R12-cloister-ordinary" and end["event"] == "released"
    first = dict(start, end=end["at"], wall=end["at"] - start["begin"], interrupted=True)
    groups = []
    jobs = []
    for i in range(0, 220, 20):
        chunk = root / f"{i:03}"
        log = b.read(chunk / "receipt.json")
        assert b.digest(chunk / "group.mp4") == log["encoding"]["sha"]
        groups.append(log["encoding"])
        jobs.extend(log["jobs"])
    assert sum(j["finished"] for j in jobs) == 220
    chunk = root / "220"
    partial = chunk / "take-220-0.log"
    start_interrupted = partial.stat().st_birthtime
    confirmed = [
        int(line.split()[1]) for line in partial.read_text().splitlines() if line.startswith("frame ")
    ]
    loss = end["at"] - start_interrupted
    assert 0 < loss < 30 and confirmed == [220, 221]
    jobs.append(
        dict(
            first=220,
            count=20,
            finished=0,
            confirmed=confirmed,
            source="take-220-0.rgba",
            file=partial.name,
            spp=64,
            config=[],
            retries=[],
            code=130,
            seconds=loss,
            reason="user_requested_lock_handoff",
            started=start_interrupted,
            log=partial.read_text(),
            errors=["Interrupted before the 20-frame group was complete"],
        )
    )
    with measure("R12-cloister-ordinary-F220-239") as (fd, last):
        rows, runs = run12.raw(fd, d, chunk, "resume", 1920, 1080, 220, 20, 1)
        assert run12.configuration(runs[-1], 1)
        rec = b.encode(chunk, 220, rows)
        b.save(chunk / "receipt.json", dict(jobs=runs, encoding=rec))
        jobs.extend(runs)
        groups.append(rec)
        sha, repeated = b.join(root, p / (tag + ".mp4"))
        raw = [a["sha"] for group in groups for a in group["frames"]]
        assert len(set(raw)) == len(raw) == 240 and not repeated
    sessions.extend([first, last])
    b.save(record, sessions)
    checks = decoded_checks(p / (tag + ".mp4"))
    companion = decoded_checks(p / (k + ".mp4"))
    b.save(p / (k + "-decoded-checks.json"), dict(base=checks, new=companion))
    v = dict(
        tag=tag,
        groups=groups,
        stock_jobs=jobs,
        checks=checks,
        check_domain="decoded after SIGINT, 240 unique source hashes retained",
        sha=sha,
        preview_repeats=repeated,
        raw_repeats=[],
    )
    # Omit extra diagnostic decoding from both timed arms, preserving a
    # conservative numerator. Include restart, encoder, group and film decode.
    total = first["wall"] + last["wall"]
    result = dict(
        scene=k,
        auto=False,
        route="ordinary",
        native=v,
        veto=[],
        sha=sha,
        wall=total,
        discount=sum(j["seconds"] for j in jobs if not j["finished"]),
        publishable=not checks["veto"],
    )
    b.save(p / (tag + ".json"), result)
    print("completed", tag, total, loss, checks["veto"], companion["veto"], flush=True)


def refs(sessions):
    folder.mkdir(exist_ok=True)
    jobs = []
    hashes = {}
    secs = 0
    for i in run12.run11.trials:
        phase = f"R12-cloister-truth-{i:03}"
        receipt = folder / (phase + ".json")
        if not receipt.exists():
            chunk = folder / f"{i:03}"
            chunk.mkdir(exist_ok=True)
            assert not any(chunk.iterdir()), "never replace a started reference measurement"
            runs = []
            with measure(phase) as (fd, m):
                imgs = b.exact(fd, d, chunk, i, 2, runs, "truth", True)
                for src in imgs:
                    src.rename(folder / src.name)
            b.save(receipt, dict(jobs=runs, meter=m))
        group = b.read(receipt)
        sessions.append(group["meter"])
        secs += group["meter"]["wall"]
        jobs.extend(group["jobs"])
        for j in (i, i + 1):
            name = f"{j:03}.png"
            hashes[name] = b.digest(folder / name)
        b.save(record, sessions)
    b.save(p / (k + "-ref256.json"), dict(jobs=jobs, hashes=hashes, wall=secs))
    b.save(
        p / (k + "-lock.json"),
        dict(
            begin=sessions[0]["begin"],
            end=sessions[-1]["end"],
            wall=sum(m["wall"] for m in sessions),
            sessions=sessions,
        ),
    )


if __name__ == "__main__":
    assert b.read(p / "freeze.json") == run12.fixed()
    assert all(b.digest(d / n) == v for n, v in b.read(p / "inputs.json")[k]["inputs"].items())
    sequence = b.read(record)
    if not (p / (tag + ".json")).exists():
        assert len(sequence) == 1
        resume(sequence)
    if not (p / (k + "-lock.json")).exists():
        refs(sequence[:3])
