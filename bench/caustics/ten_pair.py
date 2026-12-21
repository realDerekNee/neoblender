"""Paired glass experiment against the full release build on the shared Mac.

Run from the isolated renderer-integrated checkout. One invocation is one
bounded ticket, no child can acquire the lock. Fixed input allow-list only.
"""

import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path.cwd()
home = root.parents[1] / "neoblender-renderer"
target = root / "target"
release = home / "integrated/r14"
sys.path[:0] = list(map(str, [home / "tools", root / "bench/integrated"]))
import release_policy as policy
import ten_media as media
from gpu_lock import gpu_lock
from scene_profile import flag, from_file, require_effective

HEAD = "1458ecdc802da8571b0c753793793767eefe1b62"
ZONE = ZoneInfo("Asia/Taipei")
STOP = datetime.datetime(2026, 12, 21, 9, 0, tzinfo=ZONE).timestamp()
BASE = "b14"
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
PRODUCT = ("phone_dark", "speaker_light", "perfume_glass")
BLENDS = ("classroom", "monster", "spring", "junk")
SUITE = PRODUCT + BLENDS + ("water", "volume", "water_ref", "classroom_prod", "monster_prod")
CLEAN = {
    k: v
    for k, v in os.environ.items()
    if not k.startswith(
        (
            "NB_",
            "HB_",
            "BENCH_",
            "CYCLES_",
            "DENOISE",
            "SEED",
            "PHYS_",
            "INTEGRATED_",
            "GPU_QUEUE_",
            "GPU_LOCK_",
        )
    )
}
CLEAN.update(
    NB_BENCH_STOP_ON_RESET="1",
    NEOBLENDER_DAEMON="0",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    PYTHONUNBUFFERED="1",
    PYTHONDONTWRITEBYTECODE="1",
)


def stamp():
    return datetime.datetime.now(ZONE).isoformat(timespec="seconds")


def read(file):
    return json.loads(file.read_text())


def write(file, row):
    file.write_text(json.dumps(row, indent=2, default=str, allow_nan=False) + "\n")


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def job(folder, args, flags, data=None):
    folder.mkdir(parents=True, exist_ok=False)
    cmd = list(map(str, args))
    assert Path(cmd[0]).name in ("Blender", "gpu_bench", "instanced", "volume_ir", "production")
    env = dict(CLEAN, **{k: str(v) for k, v in flags.items()})
    env["INTEGRATED_STOP_AT"] = str(int(deadline))
    info = {
        "start": stamp(),
        "owner": os.getpid(),
        "command": cmd,
        "flags": flags,
        "binary": sha(Path(cmd[0])),
    }
    write(folder / "request.json", info)
    print(stamp(), folder.relative_to(out), round(deadline - time.time()), flush=True)
    child = [sys.executable, root / "bench/integrated/locked.py", "--batch-child", str(os.getpid()), *cmd]
    q = subprocess.run(child, input=data, text=True, capture_output=True, env=env, check=False)
    log = q.stderr + "\n" + q.stdout
    (folder / "run.log").write_text(log)
    if q.returncode or re.search(
        r"(?mi)^DISCARD|GPU Hang|kIOGPU|MTLCommandBufferErr|Metal retry|InnocentVictim", log
    ):
        print(log[-700:], flush=True)
        raise RuntimeError((folder, q.returncode))
    return q


def product(name, seed, tag, builds, runs):
    assert name in PRODUCT or name in ("water", "volume")
    settings = release
    src = home / "round1/scenes" / f"{name}.nb"
    w, h = 1280, 720
    flags = {
        "NB_DEVICE": "gpu",
        "BENCH_REQUIRE_GPU": 1,
        "BENCH_DEVICE": "gpu",
        "DENOISE": 1,
        "NB_BENCH_LINEAR": 1,
        "NB_PHYSICS_REFERENCE": 0,
        "NB_DENOISER": "quality",
        "NB_DEBUG": 1,
    }
    if name in PRODUCT:
        cap, tol = read(release / "recipes.json")[name][0]
        flags.update(
            NB_RENDER_CORE=0,
            NB_CORE_TRACE=0,
            NB_WAVEFRONT=1,
            NB_ADAPTIVE_MIN=1,
            NB_CORE_DIFFUSE=0,
            NB_ADAPTIVE=tol,
            NB_OIDN_PREFILTER="accurate",
            RAYON_NUM_THREADS=5,
        )
        policy.validate_product(flags, w, h, cap, seed)
    elif name == "water":
        # g14a / WATER 3072 was retired on command 214. Only an independent
        # low-cap regression, through the ordinary product path, is allowed.
        w, h, cap = 640, 360, 256
        src = root / "bench/caustics/water.nb"
        flags.update(
            NB_RENDER_CORE=0,
            NB_CORE_TRACE=0,
            NB_WAVEFRONT=1,
            NB_CORE_DIFFUSE=0,
            NB_ADAPTIVE=0.005,
            NB_OIDN_PREFILTER="accurate",
            RAYON_NUM_THREADS=5,
        )
        assert cap <= 256 and seed != 42 and not any("CAUSTICS" in k for k in flags)
    else:
        w, h, cap = 1920, 1080, 640
        src, settings = media.volume_input(sys.modules[__name__])
        flags.update(
            NB_RENDER_CORE=1,
            RAYON_NUM_THREADS=4,
            NB_VOLUME_PROFILE="scene",
            INTEGRATED_VOLUME_SETTINGS=str(settings / "volume-controls.json"),
            NB_WAVEFRONT=0,
            NB_ADAPTIVE=0.01,
            NB_CORE_FOCUS=80,
            NB_CORE_PACK=1,
        )
    saved = from_file(settings, name)
    flags.update(SEED=seed, NB_SCENE_TRANSPORT=flag(saved))
    raw_name = f"{src.stem}_{cap}spp"
    qrows = []
    for b in builds:
        folder = out / tag / b
        exe = target / b / policy.select_backend(src)
        q = job(folder, [exe, "still", src, w, h, cap, runs, folder], flags)
        require_effective(q.stderr, saved)
        (row,) = [json.loads(x) for x in q.stdout.splitlines() if x.startswith("{")]
        (hot,) = [json.loads(x[10:]) for x in q.stderr.splitlines() if x.startswith("BENCH_HOT ")]
        assert hot["seed"] == seed and len(hot["ms"]) == runs - 1 and hot["cap"] == row["spp"] == cap
        assert row["device"] == "metal" and (row["w"], row["h"]) == (w, h)
        diag = sorted(set(re.findall("nb: glass sampling .*", q.stderr)))
        checks = re.findall(r"nb: active (\d+)/(\d+) after (\d+)", q.stderr)
        last = []
        for n, pix, k in checks:
            if last and int(k) <= last[-1][0]:
                last = []
            last.append([int(k), int(n), int(pix)])
        eff = cap
        if last:
            eff = last[0][0] + sum((y[0] - x[0]) * x[1] / x[2] for x, y in zip(last, last[1:] + [[cap]]))
        raw = folder / (raw_name + ".f32")
        assert raw.stat().st_size == w * h * 12
        rec = {
            "name": name,
            "build": b,
            "w": w,
            "h": h,
            "spp": cap,
            "seed": seed,
            "input": sha(src),
            "raw": sha(raw),
            "png": sha(folder / (raw_name + ".png")),
            "diagnostic": diag,
            "hot": hot,
            "avg_spp": eff,
            "row": row,
        }
        write(folder / "result.json", rec)
        print(
            b,
            diag,
            "spp",
            round(eff, 2),
            "ms",
            hot["ms"],
            "rgb",
            rec["raw"][:10],
            rec["png"][:10],
            flush=True,
        )
        qrows.append(rec)
    print("same linear/png", *[len({r[k] for r in qrows}) == 1 for k in ("raw", "png")], flush=True)


def main(argv):
    global out, deadline
    if not __debug__:
        raise SystemExit("Assertions must be enabled")
    alias, build, *requests = argv
    assert re.fullmatch("g14[a-z0-9]*", build) and re.fullmatch("t[0-9]+", alias)
    if any(req.split(":")[0] in (*PRODUCT, "water", "volume") for req in requests):
        raise ValueError("Native benchmark retired after the perfume candidate Metal fault, t09")
    if any(req.split(":")[0] in BLENDS for req in requests):
        raise ValueError("Instance rendering retired after Spring and Junk Shop faults, t06/t10")
    if build != "g14c":
        raise ValueError("Only the frozen diagnostic build is allowed, g14a retired after Metal fault")
    assert (
        sha(target / build / "change.diff")
        == "a5c6f61629516cebbe012d547f827b6cb49b33508887f6a4e3b00b6dd32e88ac"
    )
    assert root.name == "nb-caustics-final" and all(name.split(":")[0] in SUITE for name in requests)
    assert not any(k in os.environ for k in ("GPU_LOCK_FILE", "GPU_QUEUE_DIR", "GPU_LOCK_OLD_SCRIPTS"))
    for b in [BASE, build]:
        assert (target / b / "head.txt").read_text().strip() == HEAD
        policy.require_build(read(target / b / "features.json"))
    assert (target / BASE / "change.diff").stat().st_size == 0
    out = target / "paired" / alias
    out.mkdir(parents=True, exist_ok=False)
    record = {
        "pid": os.getpid(),
        "build": build,
        "head": HEAD,
        "requests": requests,
        "joined": stamp(),
        "completed": [],
    }
    write(out / "ticket.json", record)
    print(record, flush=True)
    if time.time() >= STOP:
        raise SystemExit("no new tickets")
    with gpu_lock(cmd="nb-caustics R10 " + alias):
        deadline = time.time() + 285
        record.update(acquired=stamp())
        write(out / "ticket.json", record)
        try:
            # A previous ticket can leave its encoder winding down. Give that
            # activity one short grace period inside our total time allowance.
            # Every child must still pass the full, unchanged release guard.
            from locked import quiet, workers

            busy = workers.screen(quiet.competing(counters={}))
            if busy and time.time() < STOP:
                record["preflight"] = {"processes": sorted(busy), "grace_seconds": 12}
                print("preflight busy", sorted(busy), flush=True)
                write(out / "ticket.json", record)
                time.sleep(12)
            for req in requests:
                name, seed, count, order = req.split(":")
                minimum = {
                    "phone_dark": 20,
                    "speaker_light": 20,
                    "perfume_glass": 72,
                    "volume": 108,
                    "water": 135,
                    "water_ref": 105,
                    "classroom_prod": 70,
                    "monster_prod": 80,
                }.get(name, 145)
                if time.time() >= STOP:
                    break
                if time.time() + minimum > deadline:
                    print("defer", req, flush=True)
                    record.setdefault("deferred", []).append(req)
                    continue
                assert count in ("1", "3", "4") and order in ("ab", "ba")
                pair = [BASE, build] if order == "ab" else [build, BASE]
                tag = req.replace(":", "-")
                if name == "water_ref":
                    assert req == "water_ref:117:1:ab"
                    if (target / "paired/t10/junk-17431-3-ba/g14c/result.json").is_file():
                        media.archived_junk(sys.modules[__name__])
                    media.water_reference(sys.modules[__name__])
                elif name.endswith("_prod"):
                    media.production(sys.modules[__name__], name[:-5], int(seed), tag, pair, int(count))
                elif name in BLENDS:
                    try:
                        media.large(sys.modules[__name__], name, int(seed), tag, pair, int(count))
                    except RuntimeError as exc:
                        if str(exc) == "insufficient free space for export":
                            record.setdefault("deferred_disk", []).append(req)
                            print("defer for disk", req, flush=True)
                            continue
                        # A Blender graph rejection predates the GPU dispatch.
                        # Retain the rejection and finish independent pairs.
                        path = out / tag / "capture/run.log"
                        log = path.read_text() if path.is_file() else ""
                        rejected = (
                            "node_graph.Unsupported:" in log
                            or "ValueError: linked light Light controlled falloff" in log
                        )
                        if not rejected or re.search(
                            "DISCARD|Metal retry|InnocentVictim|kIOGPU|GPU Hang", log
                        ):
                            raise
                        record.setdefault("unsupported", []).append(req)
                        write(out / "ticket.json", record)
                        print("input unsupported", name, flush=True)
                        continue
                else:
                    product(name, int(seed), tag, pair, int(count))
                record["completed"].append(req)
                write(out / "ticket.json", record)
        finally:
            record.update(finished=stamp(), held=round(285 - deadline + time.time(), 3))
            write(out / "ticket.json", record)
    print(stamp(), "released", record["completed"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
