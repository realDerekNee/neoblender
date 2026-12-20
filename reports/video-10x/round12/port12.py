"""Test a compiled local renderer, with one shared GPU turn per suite or film probe.

Build the test binary first, then run *it*, not a Cargo process tree, with
the lock. A timeout in subprocess.run must not leave any GPU user behind.
"""

import json
import os
import re
import subprocess as sp
import sys
from pathlib import Path
from common12 import b, p, r
from single12 import measure


def build():
    args = [
        "cargo",
        "test",
        "--offline",
        "--locked",
        "--release",
        "-p",
        "neoblender-render",
        "--lib",
        "--no-run",
        "--message-format=json",
    ]
    log = sp.check_output(args, text=True)
    paths = []
    for line in log.splitlines():
        row = json.loads(line)
        if row.get("reason") == "compiler-artifact" and row["target"]["name"] == "neoblender_render":
            if row["executable"] and row["profile"]["test"]:
                paths.append(row["executable"])
        if row.get("reason") == "compiler-message" and row["message"]["level"] == "error":
            print(row["message"]["rendered"])
    (path,) = paths
    print(path, flush=True)
    return Path(path)


def suite(exe, reference):
    name = "physics" if reference else "default"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "NEOBLENDER_"))}
    env.update(NB_CACHE_DIR=str(r / "cache"), RAYON_NUM_THREADS="8")
    flags = ["--test-threads=1", "--nocapture"]
    if reference:
        env["NB_PHYSICS_REFERENCE"] = "1"
        flags.extend(["--include-ignored", "physics_", "mean_check_", "gpu_matches_cpu"])
    with measure("R12-port-" + name) as (fd, meter):
        proc = sp.run(
            [exe, *flags],
            cwd=p.parents[2] / "crates/neoblender-render",
            env=env,
            stdout=sp.PIPE,
            stderr=sp.STDOUT,
            text=True,
            pass_fds=(fd,),
        )
    log = proc.stdout
    (r / ("suite-" + name + ".log")).write_text(log)
    # Some Rust tests normally skip without hardware. Require the actual CPU/Metal comparison.
    rows = log.splitlines()
    summary = next(x for x in rows if x.startswith("test result:"))
    evidence = [
        s
        for s in rows
        if any(
            k in s
            for k in (
                "GPU vs CPU",
                "image maps metal",
                "max relative difference",
                "R+T=",
                "FAILED",
                "panicked at",
                "skipping",
                "test result:",
            )
        )
    ]
    counts = re.search(r"(\d+) passed; (\d+) failed; (\d+) ignored", summary)
    success = proc.returncode == 0 and log.count("GPU vs CPU (dof=") == 2 and "skipping" not in log
    if reference:
        success = success and "max relative difference" in log and "R+T=" in log
    print(name, summary, "verified", success, flush=True)
    return dict(
        ok=success,
        code=proc.returncode,
        counts=list(map(int, counts.groups())),
        flags=flags,
        reference=reference,
        sha=b.digest(exe),
        meter=meter,
        evidence=evidence,
    )


def probe(reference):
    # Old development fixture only. Render an actual frame through the same public animation entry point.
    label = "physics" if reference else "product"
    name = "port-tea-" + label
    d = r.parent / "r11/tea"
    exe = r / "ported"
    path = r / (name + ".rgba")
    env = dict(NB_ANIM_ORDERED_PACKET="4")
    if reference:
        env["NB_PHYSICS_REFERENCE"] = "1"
    with measure("R12-" + name) as (fd, meter):
        job, lines = b.run(
            fd, [exe, d, "512", "288", "64", "raw64", "109", "1", path], r / (name + ".log"), **env
        )
    seen = [s for s in lines if s.startswith("ordered_packet ")]
    expected = ["ordered_packet 1 mask 0" if reference else "ordered_packet 4 mask 7"]
    good = job["code"] == 0 and seen == expected and path.stat().st_size == 512 * 288 * 4
    print(name, seen, good, flush=True)
    return dict(
        ok=good,
        job=job,
        config=seen,
        expected=expected,
        sha=b.digest(exe),
        meter=meter,
        pixels=b.digest(path) if path.exists() else None,
    )


if __name__ == "__main__":
    results = p / "port-tests.json"
    tasks = sys.argv[1:] or ["default", "physics", "product-film", "physics-film"]
    exe = build() if set(tasks) & {"default", "physics"} else None
    data = b.read(results) if results.exists() else {}
    for tag in tasks:
        if tag in data:
            assert data[tag]["sha"] == b.digest(exe if tag in ("default", "physics") else r / "ported")
            continue
        if tag in ("default", "physics"):
            data[tag] = suite(exe, tag == "physics")
        else:
            assert tag in ("product-film", "physics-film")
            data[tag] = probe(tag == "physics-film")
        b.save(results, data)
    assert all(data[t]["ok"] for t in tasks)
