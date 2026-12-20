"""Use the integrated renderer, same archived linear image and current GPU control."""

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from statistics import median

from trace_port161 import BASE, REV, SCENE, SEEDS, dump, load, mb, pm, run_one
from trace_score161 import q, save

GRID = {
    "p25": (128, "0.025"),
    "p20": (128, "0.02"),
    "p16": (128, "0.016"),
    "p12": (128, "0.012"),
    "q20": (160, "0.02"),
}
BENCH = BASE / "bench"


def plan(root, write=False):
    d = root / "round166"
    lib = root.parent / "integrated"
    r = lib / "r13/stills/phone_dark"
    spec = load(r / "cycles/request.json")
    ctl = load(r / "cycles/record.json")
    src = lib / "r12/references/phone_dark"
    receipt = load(src / "receipt.json")
    prior = load(root / "round161/batch.json")
    # This older ticket was diagnostic. Only its request and scene controls apply.
    assert ctl["seed"] == 0 and ctl["cap"] == 256
    assert prior["integrated"] == REV and prior["int_sha"] == pm.digest(
        BASE / "gpu_bench"
    )
    assert ctl["reference"] == receipt["linear"]
    command = list(spec["command"])
    opt = json.loads(command[-1])
    assert command[:4] == [mb.BLENDER, "-b", "--factory-startup", "-Y"]
    assert command[5:10] == [
        "--python-exit-code",
        "1",
        "-P",
        "bench/cycles_gpu_bench.py",
        "--",
    ]
    assert (
        opt["stem"] == SCENE
        and opt["spp"] == [256]
        and opt["runs"] == 4
        and opt["threshold"] == 0.05
        and opt["integration_audit"]
        and opt["capture_linear"]
    )
    assert ctl["input"] == receipt["source"] == pm.digest(Path(command[4]))
    opt["out"] = str(d / "cycles")
    command[-1] = json.dumps(opt)
    command[-3] = str(BENCH / "cycles_gpu_bench.py")
    signed = {}
    for f in (
        "cycles_gpu_bench.py",
        "integrated/product_controls.py",
        "integrated/scene_profile.py",
        "integrated/studio_idle.py",
        "integrated/equal_noise.py",
    ):
        raw = subprocess.check_output(["git", "show", REV + ":bench/" + f])
        path = BENCH / f
        if write:
            path.parent.mkdir(exist_ok=True, parents=True)
            if not path.exists():
                path.write_bytes(raw)
        assert path.read_bytes() == raw
        signed[f] = pm.digest(path)
    assert signed["integrated/equal_noise.py"] == pm.digest(BASE / "equal_noise.py")
    assert pm.digest(Path(command[0])) == spec["program"]
    a = load(r / "auto0.025-128-365/record.json")
    assert a["input"] == prior["input"] == pm.digest(pm.work / "scenes/phone_dark.nb")
    template = {k: str(v) for k, v in a["flags"].items()}
    assert template["NB_SCENE_TRANSPORT"] == "0.0,10.0,1.0,12,4,4,12,0,8"
    assert (
        template["NB_PHYSICS_REFERENCE"] == "0"
        and template["NB_OIDN_PREFILTER"] == "accurate"
    )
    tasks = []
    for i, s in enumerate(SEEDS):
        order = list(GRID)
        for k in order[i * 2 :] + order[: i * 2]:
            cap, t = GRID[k]
            tasks.append(
                {
                    "label": f"int-{k}-{s}",
                    "spp": cap,
                    "seed": s,
                    "source": str(pm.work / "scenes/phone_dark.nb"),
                    "program": str(BASE / "gpu_bench"),
                    "flags": template | {"SEED": str(s), "NB_ADAPTIVE": t},
                }
            )
    return {
        "ctl": {
            k: v
            for k, v in ctl["row"].items()
            if k not in ("first_ms", "measured_ms", "warm_ms", "png")
        },
        "ref": ctl["reference"],
        "dir": str(src),
        "source": ctl["input"],
        "chunks": receipt["chunks"],
        "proof": pm.digest(src / "receipt.json"),
        "command": command,
        "env": spec["flags"],
        "signed": signed,
        "jobs": tasks,
        "app": prior["int_sha"],
        "revision": REV,
    }


def observed(d, p, task=None):
    """Report competing work under FIFO. Never wait for an idle workstation."""
    mb.locked()
    sys.path.insert(0, str(BENCH / "integrated"))
    import studio_idle

    script = d.resolve().parents[2] / ".worktrees/nb-studio/neoblender_bridge/worker.py"
    studio_idle.PREFIX = (
        f"{mb.BLENDER} --background --factory-startup --python {script} -- --socket "
    )
    monitor = studio_idle.Monitor()
    own = str(os.getpid())
    seen = set()
    samples = 0
    close = threading.Event()

    def check():
        nonlocal samples
        busy = []
        ps = subprocess.check_output(["ps", "-ax", "-o", "pid=,ppid=,comm="], text=True)
        for row in ps.splitlines():
            pid, pp, cmd = row.split(None, 2)
            if own in (pp, pid):
                continue
            name = Path(cmd).name
            if name in {
                "Blender",
                "neoblender",
                "gpu_bench",
                "core_bench",
                "ffmpeg",
                "ScreenCapture",
                "screencapture",
                "production",
                "volume_frames",
                "volume_ir",
                "blender",
                "hb",
                "hyperblend",
                "lightmix",
                "relight_batch",
                "cycles_bench",
                "bvh_core",
                "rt_compare",
                "sweep_full",
            } or (
                "/.worktrees/" in cmd and ("/target/" in cmd or "/neoblender-" in cmd)
            ):
                busy.append((pid, name))
        for _, name in monitor.screen(busy, running=samples > 0):
            seen.add(name)
        samples += 1

    def observe():
        try:
            while not close.wait(0.75):
                check()
        except Exception:
            seen.add("observation failed")
            raise

    check()
    watch = threading.Thread(target=observe)
    watch.start()
    try:
        (task or worker)(d, p)
    finally:
        close.set()
        watch.join()
        dump(
            d / "observer.json",
            {
                "polls": samples,
                "peers": sorted(seen),
                "clean": not seen and samples > 1,
                "owner": os.getppid(),
            },
        )
    mb.locked()


def worker(d, p):
    mb.locked()
    ref = Path(p["dir"])
    assert len(p["chunks"]) == 16
    assert all(pm.digest(ref / "chunks" / k) == v for k, v in p["chunks"].items())
    assert pm.digest(ref / "common.npy") == p["ref"]
    rec = load(ref / "receipt.json")
    assert (
        rec["args"]["spp"] == 8192
        and len(set(rec["offsets"])) == len(rec["chunks"]) == 16
        and all(i >= 0 and i % 512 == 0 for i in rec["offsets"])
    )
    assert (
        rec["row"]["device"] == "METAL"
        and not rec["row"]["adaptive"]
        and rec["row"]["denoiser"] == "NONE"
    )
    assert rec["row"]["transport"] == p["ctl"]["transport"]
    assert rec["row"]["blender"] == p["ctl"]["blender"]
    f = d / "cycles"
    f.mkdir()
    log = mb.run_child(
        p["command"],
        os.environ | {k: str(v) for k, v in p["env"].items()},
        f / "gpu.log",
    )
    (r,) = [
        json.loads(line[11:])
        for line in log.splitlines()
        if line.startswith("CYCLESJSON ")
    ]
    for key in (
        "device",
        "gpus",
        "blender",
        "transport",
        "version",
        "sample_cap",
        "threshold",
        "denoise_gpu",
        "use_light_tree",
    ):
        assert r[key] == p["ctl"][key], key
    assert len(r["measured_ms"]) == 3 and median(r["measured_ms"]) == r["warm_ms"]
    film = f / "phone_dark_256spp.f32"
    assert film.stat().st_size == 1280 * 720 * 12
    dump(f / "actual.json", r | {"hash": pm.digest(film), "film": film.name})
    print("cycles", r["warm_ms"], flush=True)
    for j in p["jobs"]:
        a = run_one(d, j)
        assert len(a["limits"]) == 4
        log = (d / j["label"] / "gpu.log").read_text()
        assert ("NB_SCENE_EFFECTIVE " + j["flags"]["NB_SCENE_TRANSPORT"] + "\n") in log
    mb.locked()


def supplement(root, ticket):
    d = root / "round166"
    p = plan(root)
    assert p == load(d / "batch.json") and not (d / "ticket.json").exists()
    dump(d / "ticket.json", {"from": str(ticket), "owner": os.getppid()})
    observed(d, p)


def score(d, p):
    if (d / "ticket.json").exists():
        info = load(d / "ticket.json")
        lease = load(Path(info["from"]) / "lease.json")
        assert lease["holder"] == info["owner"]
        if not (d / "lease.json").exists():
            dump(d / "lease.json", lease)
    owner = load(d / "lease.json")["holder"]
    obs = load(d / "observer.json")
    assert obs["owner"] == owner
    src = Path(p["dir"]) / "common.npy"
    assert pm.digest(src) == p["ref"]
    ref = q.load(src)
    assert ref.shape == (720, 1280, 3)

    def entry(tag, s, cap):
        f = d / ("cycles" if tag == "cycles" else f"int-{tag}-{s}")
        a = load(f / "actual.json")
        film = f / a["film"]
        assert a["hash"] == pm.digest(film)
        if tag != "cycles":
            r = load(f / "receipt.json")
            assert (
                r["sha"] == p["app"]
                and int(r["flags"]["SEED"]) == s
                and a["spp"] == cap
            )
            assert (
                a["device"] == "metal"
                and len(a["limits"]) == 4
                and all(not sum(map(int, x)) for x in a["limits"])
            )
        return {
            "head": REV,
            "owner": owner,
            "reference": p["ref"],
            "scene": SCENE,
            "clean": obs["clean"],
            "tag": tag,
            "seed": s,
            "cap": cap,
            "row": a,
            "linear": q.score(q.load(film, ref.shape), ref),
        }

    ctl = entry("cycles", 0, 256)
    allrows = [ctl]
    summary = []
    for k, (cap, t) in GRID.items():
        cases = [entry(k, s, cap) for s in SEEDS]
        result = q.time_of(cases, SEEDS, ctl)
        allrows += cases
        a = [r["row"] for r in cases]
        summary.append(
            {
                "tag": k,
                "spp": cap,
                "threshold": t,
                "ms": median(r["warm_ms"] for r in a),
                "trace": median(median(r["trace"]) for r in a),
                "den": median(median(r["den"]) for r in a),
                "ctrl": ctl["row"]["warm_ms"],
                "target": ctl["linear"]["noise_pct"],
                "max_noise": max(r["linear"]["noise_pct"] for r in cases),
                "max_bias": max(abs(r["linear"]["bias_pct"]) for r in cases),
                "rgb": max(r["linear"]["worst_pct"] for r in cases),
                "passes": sum(q.passes(r["linear"], ctl["linear"]) for r in cases),
                "speed": ctl["row"]["warm_ms"] / result if result else "",
            }
        )
    save(d / "summary.csv", summary)
    dump(d / "scores.json", allrows)
    save(
        d / "quality.csv",
        [
            {
                "tag": r["tag"],
                "seed": r["seed"],
                "ms": r["row"]["warm_ms"],
                **r["linear"],
                "pass": q.passes(r["linear"], ctl["linear"]),
            }
            for r in allrows
        ],
    )


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    op = sys.argv[2]
    d = root / "round166"
    p = plan(root, op == "prepare")
    if op == "prepare":
        assert (d / "PLAN.md").exists()
        if not (d / "batch.json").exists():
            dump(d / "batch.json", p)
    assert load(d / "batch.json") == p
    if op == "run":
        assert not (d / "cycles").exists()
        mb.quiet.MAX_JOB_SECONDS = 236
        mb.batch(d, str(root), "worker")
    elif op == "worker":
        observed(d, p)
    elif op == "score":
        score(d, p)
