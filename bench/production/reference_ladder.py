"""Accumulate paired disjoint Cycles films, releasing the shared GPU after each batch."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image
from run import BLENDER, ROOT, SCENES, quiet

# Chunks per stream per lease. Original camera, resolution and path settings.
PLANS = {"classroom": (32, 8), "monster": (32, 8), "fur": (16, 4), "flat": (32, 8)}
FIRST_SEED = 31000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, data):
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2))
    tmp.replace(path)


def psnr(a, b):
    with Image.open(a) as one, Image.open(b) as two:
        if one.size != two.size or one.height != 1080:
            raise ValueError("wrong film dimensions")
        diff = np.asarray(one.convert("RGB"), dtype=np.float32) - np.asarray(two.convert("RGB"))
    mse = float(np.mean(diff**2, dtype=np.float64))
    if not mse:
        raise ValueError("identical films cannot establish independence")
    return 10 * math.log10(255**2 / mse)


def inputs(name):
    src = Path("target/scenes", SCENES[name] + ".blend").resolve(strict=True)
    files = [src, Path("bench/production/config.py"), Path("bench/production/cycles.py")]
    stat = Path(BLENDER).stat()
    return dict(source=[digest(p) for p in files], blender=[stat.st_size, stat.st_mtime_ns])


def validate_streams(state):
    spp, pairs = PLANS[state["name"]]
    total = 0
    for batch in state["batches"]:
        if (
            batch["spp"] != spp
            or batch["chunks"] != 2 * pairs
            or batch["first"] != FIRST_SEED + 2 * total // spp
            or len(batch["ms"]) != 2 * pairs
        ):
            raise ValueError("overlapping or incomplete reference streams")
        total += spp * pairs
    history = state["history"]
    prev = 0
    for entry in history:
        n = entry["spp"]
        if not prev < n <= total or n % (pairs * spp) or not math.isfinite(entry["db"]):
            raise ValueError("invalid development history")
        prev = n
    if total != state["spp"] or not total or state["complete"] != bool(history and history[-1]["db"] > 40):
        raise ValueError("inconsistent reference status")
    if state["complete"] and prev != total or any(row["db"] > 40 for row in history[:-1]):
        raise ValueError("continued after reaching target")


def status(folder, name, signature):
    path = folder / "state.json"
    if not path.exists():
        return dict(name=name, inputs=signature, batches=[], spp=0, history=[], complete=False)
    state = json.loads(path.read_text())
    if state["name"] != name or state["inputs"] != signature:
        raise ValueError("changed scene, Blender or sampling code")
    validate_streams(state)
    if digest(folder / state["file"]) != state["sha256"]:
        raise ValueError("damaged checkpoint")
    return state


def render(folder, state):
    name = state["name"]
    spp, pairs = PLANS[name]
    offset = state["spp"] // spp
    if state["spp"] != offset * spp or state["complete"]:
        raise ValueError("invalid stream state")
    target = state["spp"] + spp * pairs
    stride = 1024 if name == "flat" and target > 4096 else 512
    develop = target % stride == 0 or (name != "flat" and target >= 2560 and target % 256 == 0)
    seed = FIRST_SEED + 2 * offset
    job = dict(
        name=name,
        height=1080,
        profile="scene",
        ref=True,
        seed=seed,
        runs=1,
        chunks=2 * pairs,
        spp=spp,
        tag="independent",
        out=str(folder),
        part=0,
        parts=1,
        ladder=dict(offset=offset, previous=state.get("file"), develop=develop),
    )
    if shutil.disk_usage(folder).free < 10 << 30:
        raise RuntimeError("less than 10 GiB free")
    src = Path("target/scenes", SCENES[name] + ".blend").resolve(strict=True)
    cmd = [
        BLENDER,
        "-b",
        "--factory-startup",
        "-Y",
        "--disable-depsgraph-on-file-load",
        "-t",
        "5",
        str(src),
        "--python-exit-code",
        "2",
        "-P",
        "bench/production/cycles.py",
        "--",
        json.dumps(job),
    ]
    log = folder / f"batch-{target}.log"
    print(name, state["spp"], "->", target, "per film", flush=True)
    for _ in range(6):
        with log.open("w") as stream, contextlib.redirect_stdout(stream):
            rc = quiet.main(cmd, worker_nice=12)
        if rc != 75:
            break
        time.sleep(3)
    if rc:
        raise SystemExit(rc)
    (row,) = [json.loads(x[7:]) for x in log.read_text().splitlines() if x.startswith("RESULT ")]
    if row["seeds"] != list(range(seed, seed + 2 * pairs)) or row["denoise"] or row["height"] != 1080:
        raise ValueError("seed or film mismatch")
    settings = {
        k: row[k]
        for k in (
            "device",
            "width",
            "height",
            "controls",
            "source_controls",
            "exposure",
            "frame",
            "blender",
            "applied_profile",
        )
    }
    if (
        settings != state.setdefault("settings", settings)
        or settings["controls"] != settings["source_controls"]
    ):
        raise ValueError("changed transport")
    f = folder / "next.linear"
    data = np.memmap(f, mode="r", dtype="<f8").reshape(2, 1080, row["width"], 3)
    if not np.isfinite(data).all() or np.array_equal(data[0], data[1]):
        raise ValueError("invalid linear films")
    del data
    number = len(state["batches"])
    state["batches"].append(dict(first=seed, chunks=2 * pairs, spp=spp, ms=row["ms"]))
    with_name = folder / f"pair-{number % 2}.linear"
    f.replace(with_name)
    state.update(spp=target, file=with_name.name, sha256=digest(with_name))
    if develop:
        films = [folder / f"cycles-{target}-{x}.png" for x in "AB"]
        for x, path in zip("AB", films):
            (folder / f"next-{x}.png").replace(path)
        db = psnr(*films)
        state["history"].append(dict(spp=target, db=db, png=[digest(f) for f in films]))
        state["complete"] = db > 40
        print("PAIR", name, target, round(db, 5), flush=True)
    atomic_json(folder / "state.json", state)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("names", nargs="+", choices=list(PLANS))
    p.add_argument("--batches", type=int, help="limit the number of new leases for a smoke test")
    args = p.parse_args()
    root = args.folder.resolve()
    if ROOT not in root.parents:
        p.error("use a fresh subfolder of target/production")
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="120",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
        NB_BENCH_MEASURE_LAUNCH="1",
    )
    with (root / "owner").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_NB | fcntl.LOCK_EX)
        signatures = {s: inputs(s) for s in args.names}
        count = 0
        while True:
            pending = []
            for name, sig in signatures.items():
                d = root / name
                d.mkdir(exist_ok=True)
                st = status(d, name, sig)
                if not st["complete"]:
                    pending.append((name, d, st))
            if not pending or (args.batches is not None and count >= args.batches):
                return
            # Round-robin across active scenes. Each chunk and each lease
            # includes a cool-down. There is never more than one GPU child.
            _, folder, st = min(pending, key=lambda item: len(item[2]["batches"]))
            render(folder, st)
            count += 1
            time.sleep(3)


if __name__ == "__main__":
    main()
