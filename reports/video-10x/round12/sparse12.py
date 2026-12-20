"""One unmeasured 256 spp reference sequence with an explicit timeline. No timed output is rebuilt."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys

from common12 import b, p, r
from single12 import measure
import run12

base = p.parents[2]
scene = "cloister"
raw = r / (scene + "-ref256")
program = r / "reference_strip"
build_info = p / "reference-program.json"
starts = run12.run11.trials
expected = [x for i in starts for x in (i, i + 1)]


def generated():
    source = "crates/neoblender-cli/examples/film.rs"
    freeze = b.read(p / "freeze.json")
    data = subprocess.check_output(["git", "show", freeze["engine_commit"] + ":" + source], cwd=base)
    assert hashlib.sha256(data).hexdigest() == freeze["source"][source]
    code = data.decode()
    # Replace only two index lookups. One scene load, one AnimSequenceRenderer,
    # no inter-frame postprocessing, original 10007+i sequence and unchanged shaders.
    before = "    let frames: Vec<_> = (begin..begin + count)"
    after = """    assert_eq!(args[5], "ref");
    assert_eq!(spp, 256);
    let sparse: Vec<usize> = std::env::var("R12_REFERENCE_TIMES").unwrap()
        .split(',').map(|s| s.parse().unwrap()).collect();
    assert_eq!(sparse.len(), count);
    assert!(sparse.windows(2).all(|x| x[0] < x[1]));
    let frames: Vec<_> = sparse.iter().copied()"""
    index = "                let i = begin + j;"
    assert code.count(before) == code.count(index) == 1
    return code.replace(before, after).replace(index, "                let i = sparse[j];")


def build():
    freeze = b.read(p / "freeze.json")
    assert freeze == run12.fixed()
    for name, h in freeze["source"].items():
        if name.startswith("crates/"):
            assert b.digest(base / name) == h
    subprocess.run(
        ["git", "diff", "--exit-code", freeze["engine_commit"], "--", "crates/neoblender-render"],
        cwd=base,
        check=True,
    )
    # Only the generated adapter exists temporarily while Cargo discovers the example.
    path = base / "crates/neoblender-cli/examples/reference_strip.rs"
    code = generated()
    with path.open("x") as out:
        out.write(code)
    try:
        subprocess.run(
            [
                "cargo",
                "build",
                "--offline",
                "--locked",
                "--release",
                "-p",
                "neoblender-cli",
                "--example",
                "reference_strip",
                "--example",
                "film",
            ],
            cwd=base,
            check=True,
        )
        source = b.digest(path)
        shutil.copyfile(base / "target/release/examples/reference_strip", program)
        program.chmod(0o755)
        b.save(
            build_info,
            dict(
                adapter=source,
                executable=b.digest(program),
                engine=freeze["engine_commit"],
                original=b.digest(r / "frozen"),
                cargo_film=b.digest(base / "target/release/examples/film"),
            ),
        )
    finally:
        if path.read_text() == code:
            path.unlink()


def continue_references():
    meta = b.read(build_info)
    assert b.read(p / "freeze.json") == run12.fixed()
    assert (
        meta["executable"] == b.digest(program)
        and meta["adapter"] == hashlib.sha256(generated().encode()).hexdigest()
    )
    assert meta["original"] == meta["cargo_film"] == b.digest(r / "frozen")
    assert all(b.digest(r / scene / n) == v for n, v in b.read(p / "inputs.json")[scene]["inputs"].items())
    record = p / (scene + "-sessions.json")
    sessions = b.read(record)
    jobs = []
    for i in starts:
        log = raw / f"R12-cloister-truth-{i:03}.json"
        if not log.exists():
            break
        group = b.read(log)
        jobs.extend(group["jobs"])
        assert group["meter"] == sessions[3 + starts.index(i)]
    done = 2 * (len(sessions) - 3)
    assert 6 <= done < 20 and sum(j["finished"] for j in jobs) == done
    assert not (p / (scene + "-lock.json")).exists()
    frames = expected
    dest = r / "cloister-reference-sequence"
    dest.mkdir()
    with measure("R12-cloister-reference-sequence") as (fd, measurement):
        job, lines = b.run(
            fd,
            [program, r / scene, "1920", "1080", "256", "ref", "0", str(len(frames)), dest],
            dest / "strip.log",
            R12_REFERENCE_TIMES=",".join(map(str, frames)),
        )
    ids = [int(line.split()[1]) for line in lines if line.startswith("frame ") and " at " in line]
    job.update(confirmed=ids, spp=256, count=len(frames), finished=len(ids), source=dest.name)
    controls = {}
    for i in frames[:done]:
        name = f"{i:03}.png"
        controls[name] = [b.digest(raw / name), b.digest(dest / name) if (dest / name).exists() else None]
    matched = all(a == c for a, c in controls.values())
    detail = dict(controls=controls, matched=matched, job=job, meter=measurement, adapter=meta)
    b.save(p / "reference-strip.json", detail)
    print("shared control frames", len(controls), "exact", matched, "sequence", ids, flush=True)
    if job["code"] or not matched or ids != expected or job["result"]["frames"] != len(frames):
        sys.exit("Reject entire reference strip. Only the original per-pair receipts are usable.")
    assert job["result"]["spp"] == 256
    for i in frames[done:]:
        name = f"{i:03}.png"
        assert not (raw / name).exists()
        os.link(dest / name, raw / name)
    hashes = {f"{i:03}.png": b.digest(raw / f"{i:03}.png") for i in frames}
    jobs.append(job)
    sessions.append(measurement)
    b.save(record, sessions)
    b.save(
        p / (scene + "-ref256.json"),
        dict(jobs=jobs, hashes=hashes, strip_controls=done, wall=sum(m["wall"] for m in sessions[3:])),
    )
    b.save(
        p / (scene + "-lock.json"),
        dict(
            begin=sessions[0]["begin"],
            end=sessions[-1]["end"],
            wall=sum(m["wall"] for m in sessions),
            sessions=sessions,
        ),
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--build", action="store_true")
    if args.parse_args().build:
        build()
    else:
        continue_references()
