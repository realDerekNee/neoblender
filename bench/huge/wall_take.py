"""Live Spring shots. A lease covers a *pair* of uninterrupted Blender sessions."""

import argparse
import contextlib
import hashlib
import json
import os
import signal
import subprocess as sp
import time
from pathlib import Path

from official import PINNED, asset
from playback import validate_wall
from run import BLENDER, compiler_bytes, footprint, gpu_lease, quiet
from shared_film import allocate


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def descendants(pid):
    tree = {}
    for line in sp.check_output(
        ["ps", "-ax", "-o", "pid=,ppid="], text=True
    ).splitlines():
        child, parent = map(int, line.split())
        tree.setdefault(parent, []).append(child)
    ids = [pid]
    for node in ids:
        ids.extend(tree.get(node, ()))
    return ids


def launch(command, folder, env, lock, fd, timeout):
    # A single monitored process group includes the embedded Blender and
    # the live Metal worker. Never signal a compiler service or a peer.
    started = time.monotonic()
    peak = total = 0
    busy = set()
    counters = {}
    if not quiet.owns(lock) or quiet.competing(counters=counters):
        raise RuntimeError("lost lease or busy Studio")
    with (
        (folder / "run.log").open("w") as log,
        (folder / "memory.csv").open("w") as mem,
    ):
        proc = sp.Popen(
            command,
            env=env,
            start_new_session=True,
            stdout=log,
            stderr=sp.STDOUT,
            pass_fds=() if fd is None else (fd,),
        )
        try:
            while proc.poll() is None:
                ids = descendants(proc.pid)
                rss = sum(footprint(pid) or 0 for pid in ids)
                # Include the monitor and all XPC Metal compilers, even those
                # serving other users. Leave at least 33 GiB of the 64 GiB Mac.
                external = compiler_bytes() + (footprint(os.getpid()) or 0)
                peak = max(peak, rss)
                total = max(total, rss + external)
                elapsed = time.monotonic() - started
                print(f"{elapsed:.4f},{rss},{external}", file=mem, flush=True)
                if not rss and proc.poll() is None:
                    raise RuntimeError("memory probe unavailable")
                if total > 31 << 30:
                    raise MemoryError("Studio memory guard")
                if not quiet.owns(lock) or elapsed > timeout:
                    raise RuntimeError("lost lease or timeout")
                busy.update(
                    (pid, cmd)
                    for pid, cmd in quiet.competing(proc, counters)
                    if int(pid) not in ids
                )
                time.sleep(0.25)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
    meta = {
        "peak": peak,
        "with_compilers": total,
        "contested": sorted(busy),
        "rc": proc.returncode,
        "lock": str(quiet.LOCK),
    }
    (folder / "resources.json").write_text(json.dumps(meta))
    if proc.returncode or busy or not quiet.owns(lock):
        raise RuntimeError(f"incomplete or contested session {folder} {meta}")
    return meta


def execute(folder, snapshot, binary, backend, count, seed, upper, lower, lock):
    src = asset("spring").resolve()
    if digest(src) != PINNED["spring"]:
        raise ValueError("different Spring scene")
    native = backend == "neo"
    folder.mkdir(parents=True, exist_ok=False)
    cfg = {
        "scene": "spring",
        "backend": backend,
        "sha256": PINNED["spring"],
        "src": str(src),
        "dest": str(folder),
        "wall": True,
        "debug": False,
        "auto_threads": True,
        "compositor": "project",
        "queue": "default",
        "persistent": True,
        "seed": seed,
        "take": list(range(count)),
        "skeletal": True,
        "upper": upper,
        "lower": lower,
        "sweep": ",".join([f"{upper if native else 32}:{seed}:1"] * count),
    }
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("NB_", "CYCLES_CONCURRENT_STATES_"))
    }
    env["RAYON_NUM_THREADS"] = "6"
    with allocate(snapshot, 1) if native else contextlib.nullcontext() as fd:
        if native:
            cfg.update(
                snapshot=str(snapshot),
                binary=str(binary),
                film_fd=fd,
                signature=digest(binary),
            )
            env["NB_INSTANCED_ARCHIVES"] = str(folder.parent / "archives")
        cmd = [
            BLENDER,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "0",
            str(src),
            "--python-exit-code",
            "2",
            "-P",
            str(Path(__file__).with_name("project.py").resolve()),
            "--",
            "--skeletal",
            json.dumps(cfg),
        ]
        (folder / "request.json").write_text(json.dumps(cfg, indent=2))
        stats = launch(cmd, folder, env, lock, fd, 700)
    log = (folder / "run.log").read_text()
    if any(
        x in log
        for x in [
            "Metal retry",
            "GPU Hang",
            "Error Domain=MTL",
            "fallback to CPU",
            "Traceback (most recent call last)",
        ]
    ):
        raise RuntimeError("unexpected error in log")
    (doc,) = [json.loads(s[7:]) for s in log.splitlines() if s.startswith("RESULT ")]
    doc.update(job=cfg, resources=stats)
    if (
        len(doc["rows"]) != count
        or not doc["persistent"]
        or doc["configured"] != ["CPU", "AUTO"]
    ):
        raise ValueError("missing frames or compositor")
    last = 0
    for i, row in enumerate(doc["rows"]):
        validate_wall(row, last, native=native)
        last = row["wall_ns"]["stop"]
        if (
            row["step"] != i
            or row["seed"] != seed
            or row["spp"] != (upper if native else 32)
        ):
            raise ValueError("wrong exposure")
        stem = folder / f"{i}-{row['spp']}-{seed}"
        if digest(stem.with_suffix(".rgb")) != row["rgb_sha256"]:
            raise ValueError("invalid film")
        row["png_sha256"] = digest(stem.with_suffix(".png"))
    if native:
        raw = doc["live"]["renderer"]
        if not (
            raw["metal_rt"]
            and raw["shared_film"]
            and raw["live"]
            and raw["seed"] == seed
            and raw["spp"] == upper
            and raw.get("minimum_spp") == lower
            and not raw["border"]
            and not raw["replay"]
            and len(raw["frame_updates"]) == count == len(doc["live"]["packets"])
        ):
            raise ValueError("unexpected renderer")
        for i, (p, r, u) in enumerate(
            zip(doc["live"]["packets"], doc["rows"], raw["frame_updates"], strict=True)
        ):
            if (
                p["step"] != i
                or p["pose"] != r["pose"]
                or p["meshes"] != u["meshes"]
                or p["moved"] != u["moved"]
                or (
                    i
                    and (
                        p["moved"] != 18 or not p["meshes"] or p["radial_delta"] <= 1e-6
                    )
                )
            ):
                raise ValueError("missing live deformation")
    (folder / "result.json").write_text(json.dumps(doc, indent=2))
    return doc


def pair(a, b):
    if (
        a["transport"] != b["transport"]
        or a["version"] != b["version"]
        or a["cpu_threads"] != b["cpu_threads"]
        or a["configured"] != b["configured"]
        or a["job"]["backend"] != "cycles"
        or b["job"]["backend"] != "neo"
    ):
        raise ValueError("mixed sessions")
    result = []
    for i, (x, y) in enumerate(zip(a["rows"], b["rows"], strict=True)):
        if (
            x["pose"] != y["pose"]
            or (x["step"], x["seed"]) != (y["step"], y["seed"])
            or x["step"] != i
        ):
            raise ValueError("different pose or exposure")
        c = validate_wall(x, native=False)
        n = validate_wall(y, native=True)
        if i:
            result.append(
                {"step": i, "frame": i + 5, "cycles": c, "neo": n, "ratio": c / n}
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "snapshot", "binary"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seed", type=int, default=17431)
    parser.add_argument("--count", type=int, default=25)
    args = parser.parse_args()
    with gpu_lease() as lock:
        result = [
            execute(
                (args.folder / k).resolve(),
                args.snapshot.resolve(),
                args.binary.resolve(),
                k,
                args.count,
                args.seed,
                24,
                8,
                lock,
            )
            for k in ("cycles", "neo")
        ]
        print(json.dumps(pair(*result)))
