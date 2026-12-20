"""Local Mac benchmark runner. Each render uses the workspace GPU queue."""

import contextlib
import fcntl
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "core"))
import quiet

sys.path.pop(0)  # Do not shadow caustics/score.py with the core CLI.

work = Path("target/caustics").resolve()
out = Path(os.getenv("CAUSTICS_OUT", "../../neoblender-renderer/caustics")).resolve()
studio = out.parent / "round1/eq5"
new = ("water", "whisky", "ring")
scenes = ("perfume_glass", *new)
blender = "/Applications/Blender.app/Contents/MacOS/Blender"


def size(name):
    return (1280, 720) if name == scenes[0] else (640, 360)


def trial_diagnostics(log):
    """Read only the latest attempt, including archived pre-queue captures."""
    return log.read_text().rsplit("clear / flock + PID", 1)[-1].rsplit("clear / GPU queue + PID", 1)[-1]


class GpuRounds:
    """One serial worker. Only the shared gpu_lock helper ever queues or releases GPU work."""

    def __init__(self):
        self.lease = contextlib.ExitStack()
        self.started = None
        self.high = {}
        self.number = 0
        self.single_round = False
        self.contention_grace = 0
        self.idle_tick = False

    def release(self):
        self.lease.close()
        self.started = None

    def before(self, args):
        # Conservative seconds for the *next* indivisible render. Leave
        # slack for the driver's first compilation and scene variation.
        if Path(args[0]).name == "Blender":
            kind = "strip" if any(str(x).startswith(("strip", "band", "part", "edge")) for x in args) else "cycles"
            estimate = 65 if kind == "strip" else 150
            if len(args) > 6 and "product6" in Path(args[-4]).parts:
                scene, stage = str(args[-5]), str(args[-2])
                if stage.startswith("film"):
                    n = int(str(args[-1]).split("_")[0])
                    kind = f"split-{scene}-{args[-3]}-{n}"
                    estimate = (35 if str(args[-3]) == "640" else
                                (25 if n<=576 else 58) if scene=="ring" else
                                18 if n<=128 else 32 if n<=256 else 43 if n<=384 else 55 if n<=512 else 103)
                elif stage.startswith("join"):
                    kind, estimate = "linear-merge", 20
                elif stage.startswith("band"):
                    # One 1920 x 135 fixed-spp camera region. Reserve
                    # additional time for the longest through-glass rays.
                    kind = "band-" + scene
                    estimate = {"water": 68, "ring": 65, "whisky": 115, "perfume_glass": 65}.get(scene, 115)
                elif stage.startswith("edge"):
                    kind, estimate = "edge", 55
                elif stage.startswith("prob"):
                    kind, estimate = "focus", 18
                elif str(args[-3]) == "640":
                    kind, estimate = ("small-ref", 105) if stage=="full" else ("small-cycles", 40)
                elif stage.startswith("tier") and str(args[-3]) == "1920":
                    kind = "tier-" + scene
                    estimate = {"water": 85, "ring": 55 if stage == "tier1536" else 145, "whisky": 80, "perfume_glass": 60}.get(scene, 150)
        elif "1920" in args:
            kind, estimate = "hd", 70
            if "product6" in Path(args[-1]).parts and len(args)>6 and args[1]=="still":
                # Cold single-frame scans under the R6 product profile.
                kind, estimate = "product-hd", 40
        else:
            kind, estimate = "short", 18
        needed = max(estimate, self.high.get(kind, 0))
        if self.started is not None and time.monotonic() - self.started + needed > 280:
            self.release()
        if self.started is None:
            if self.number and self.single_round:
                print("End of single GPU round", flush=True)
                raise SystemExit(0)
            self.number += 1
            self.lease.enter_context(quiet.gpu_lock(cmd=f"nb-caustics serial batch {self.number}"))
            self.started = time.monotonic()  # FIFO wait is outside the budget.
        return kind

    def render(self, args):
        kind = self.before(args)
        t0 = time.monotonic()
        # quiet checks the ticket owner's PID and the inode while the
        # official helper re-enters the current process's existing lease.
        # A cold render can exceed the estimate. Keep the existing child
        # watchdog, but cap it by the time left in this specific round.
        # Leave time for the direct child to exit and the FIFO to release.
        key = "NB_BENCH_TIMEOUT_S"
        prior = os.environ.get(key)
        remaining = max(1, int(295 - (t0 - self.started)))
        try:
            os.environ[key] = str(min(int(prior or "300"), remaining))
            self.idle_tick = False
            result = quiet.main(args.copy())
        except BaseException:
            self.release()
            raise
        finally:
            if prior is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prior
        self.high[kind] = max(self.high.get(kind, 0), 1.3 * (time.monotonic() - t0))
        # A dormant process accounting tick invalidates this sample.
        # A fresh measurement can use the remainder of the same lease.
        # A short-lived collision can also clear during an R9 ticket.
        # That sample is still discarded. At most three short pauses
        # per ticket; a completely fresh quiet.main() admission is
        # mandatory. No retries here on resets, timeout or loss of PID.
        retry_idle = result == 75 and self.idle_tick
        if (result == 75 and not retry_idle and self.contention_grace > 0
                and time.monotonic() - self.started < 245):
            self.contention_grace -= 1
            with quiet.lease() as owner:
                time.sleep(3)
                retry_idle = quiet.owns(owner)
        if (result and not retry_idle) or time.monotonic() - self.started >= 280:
            self.release()
        return result


_worker = None


@contextlib.contextmanager
def serial_worker():
    """Serialize this worktree's invocations before any enters the shared GPU FIFO."""
    global _worker
    if _worker is not None:
        yield _worker
        return
    work.mkdir(parents=True, exist_ok=True)
    # Process-local admission across the bench CLIs. This file is in the
    # ignored build directory, independent of the workspace GPU protocol.
    # A single blocking OS call: no polling, lock deletion or PID cleanup.
    with (work / "serial-worker").open("a") as admission:
        fcntl.lockf(admission, fcntl.LOCK_EX)
        _worker = GpuRounds()
        try:
            yield _worker
        finally:
            worker, _worker = _worker, None
            worker.release()


def cpu_reference(log, args):
    """One CPU-only reference or join per shared FIFO ticket, never a timed row."""
    argv = list(map(str, args))
    if (argv[0] != blender or str(here/"glass_cycles.py") not in argv
            or not argv[-2].startswith(("filmringcpu","filmcaskcpu","joinring","joinwhisky"))):
        raise ValueError("Unexpected reference operation")
    with serial_worker() as worker:
        # A single CPU film can occupy 200–245 seconds. Do not share
        # its lease with the previous film, even after a short draw.
        worker.release()
        worker.before(argv)
        try:
            with quiet.lease() as owner, log.open("w") as stream:
                print("CPU reference / FIFO PID",os.getpid(),time.strftime("%FT%T"),file=stream,flush=True)
                env = dict(os.environ, NB_REFERENCE_PARENT=str(os.getpid()))
                subprocess.run(argv, stdout=stream, stderr=subprocess.STDOUT,
                               env=env, check=True, timeout=max(1,290-(time.monotonic()-worker.started)))
                if not quiet.owns(owner):
                    raise RuntimeError("Reference lost its FIFO lease")
        finally:
            worker.release()


def guarded(log, args, **env):
    log.parent.mkdir(parents=True, exist_ok=True)
    args = list(map(str, args))
    print(log.stem, time.strftime("%T"), flush=True)
    old = os.environ.copy()
    for key in list(os.environ):
        if key.startswith("NB_CAUSTICS_"):
            del os.environ[key]
    os.environ.update(
        BENCH_REQUIRE_GPU="1",
        BENCH_DEVICE="gpu",
        NB_BENCH_STOP_ON_RESET="1",
        NB_CACHE_DIR=str(work / "cache"),
        NEOBLENDER_DAEMON="0",
        NEOBLENDER_BLENDER_MODE="oneshot",
        TMPDIR=str(work),
    )
    os.environ.update({k: str(v) for k, v in env.items()})
    try:
        with serial_worker() as worker, log.open("a") as err, contextlib.redirect_stderr(err):
            for _ in range(1 if log.stem.startswith("band") else 4):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = worker.render(args)
                if code == 75:
                    err.flush()
                    continue
                err.write(buf.getvalue())
                if code:
                    raise RuntimeError(f"{log} exit {code}")
                return buf.getvalue().splitlines()
        raise RuntimeError(f"{log} contention")
    finally:
        os.environ.clear()
        os.environ.update(old)


def executable(version, name="gpu_bench"):
    # Archived step builds are optional. Each experiment has explicit feature flags.
    path = work / version / name
    if version in ("v1", "v3", "v4") and not path.exists():
        return work / "pilot" / name
    if version and version not in ("base", "short") and not path.exists():
        return work / name
    return path


def nb(
    name,
    tag,
    spp=128,
    runs=3,
    seed=42,
    *,
    classic=False,
    den=True,
    adaptive=0,
    binary="",
    dump=False,
    **options,
):
    folder = out / tag / name
    w, h = size(name)
    flags = {
        "SEED": seed,
        "NB_RENDER_CORE": int(not classic),
        "NB_ADAPTIVE": adaptive,
        "DENOISE": int(den),
        "NB_CORE_DIFFUSE": 0,
    }
    if dump:
        flags.update(NB_DUMP_AOV=work / f"{name}-{tag.replace('/', '-')}")
    if name == "water":
        flags["NB_CAUSTICS_SHARP"] = 1
        if binary == "base":
            binary = "sharp"
    flags.update(options)
    rows = guarded(
        folder / "render.log",
        [executable(binary), "still", here / (name + ".nb"), w, h, spp, runs, folder],
        **flags,
    )
    rows = [json.loads(r) for r in rows]
    assert [x["spp"] for x in rows] == list(map(int, str(spp).split(",")))
    for row in rows:
        assert (row["device"], row["scene"], row["w"], row["h"]) == ("metal", name, w, h)
        assert Path(row["png"]).is_file()
        row.update(seed=seed, runs=runs, adaptive=adaptive, flags={k: str(v) for k, v in flags.items()})
        print(name, tag, row["spp"], row["denoiser"], round(row["warm_ms"] or row["first_ms"], 2), flush=True)
    (folder / "results.json").write_text(json.dumps(rows, indent=2))


def export(name):
    assert name in new
    # One-shot Blender child, no shared bridge or daemon. Export is untimed.
    env = dict(os.environ, NEOBLENDER_DAEMON="0", NEOBLENDER_BLENDER_MODE="oneshot", TMPDIR=str(work))
    with serial_worker() as worker:
        worker.before(["Blender"])
        with quiet.lease() as holder:
            if quiet.competing() or not quiet.owns(holder):
                raise RuntimeError("GPU export preflight failed")
            print("export", name, flush=True)
            with (work / f"{name}.log").open("w") as log:
                subprocess.run(
                    [
                        Path("target/release/neoblender").resolve(),
                        "eval",
                        here / (name + ".nb"),
                        "--blend",
                        work / (name + ".blend"),
                        "-W",
                        "640",
                        "-H",
                        "360",
                    ],
                    stdout=log,
                    stderr=log,
                    env=env,
                    check=True,
                    timeout=60,
                )


def cycles(name, tag, stage, parts):
    blend = (studio / "blend" if name == scenes[0] else work) / (name + ".blend")
    assert blend.is_file(), f"Export {name} before benchmarking"
    folder = out / tag / name
    lines = guarded(
        folder / (stage + ".log"),
        [
            blender,
            "-b",
            blend,
            "--python-exit-code",
            "1",
            "--python",
            here / "cycles.py",
            "--",
            name,
            folder,
            stage,
            parts,
        ],
    )
    rows = [json.loads(r[4:]) for r in lines if r.startswith("ROW ")]
    assert rows and all(x["gpus"] and x["device"] == "metal" and x["scene"] == name for x in rows)
    assert not any("GPU rendering failed" in r or "Metal error" in r for r in lines)
    print(name, stage, [round(x.get("warm_ms", x.get("total_ms", 0))) for x in rows], flush=True)
    (folder / (stage + ".json")).write_text(json.dumps(rows, indent=2))


def reference(name):
    parts = studio / "ref_chunks" / name if name == scenes[0] else out / "reference" / name
    if name in new:
        for k in range(0, 8192, 2048):
            key = f"chunk{k}"
            if not (parts / (key + ".json")).is_file():
                cycles(name, "reference", key, "-")
    cycles(name, "reference", "combine", parts)


# Registered CPU diagnostics; the full frame / warm measurements stay on Metal.
patches = {
    "perfume_glass": (614, 350, 118, 50),
    "ring": (266, 31, 108, 64),
    "water": (316, 265, 144, 72),
    "whisky": (270, 122, 104, 72),
}


def check_patch(name):
    dest = out / "cpu8192" / name
    dest.mkdir(parents=True, exist_ok=True)
    width, height = size(name)
    rect = patches[name]
    for delta in (0, 1) if name == "perfume_glass" else (0,):
        file = dest / f"d{delta}.png"
        flags = {
            "NB_RENDER_CORE": 1,
            "NB_ADAPTIVE": 0,
            "NB_CAUSTICS_DELTA": delta,
            "NB_CAUSTICS_SHARP": int(name == "water"),
            "RAYON_NUM_THREADS": 10,
            "BENCH_REQUIRE_GPU": 0,
        }
        lines = guarded(
            file.with_suffix(".log"),
            [
                work / "core_bench",
                here / (name + ".nb"),
                "cpu",
                8192,
                ",".join(map(str, rect)),
                file,
                width,
                height,
            ],
            **flags,
        )
        row = json.loads(lines[-1])
        assert row["rect"] == list(rect) and row["device"] == "cpu" and row["spp"] == 8192
        row.update(scene=name, flags=flags, png=str(file))
        file.with_suffix(".json").write_text(json.dumps(row, indent=2))
        print("CPU check", name, rect, delta, flush=True)


def main(stage, names):
    for name in names:
        assert name in scenes
        if stage in ("v2", "v3", "v4"):
            binary = stage
            flags = {"NB_CAUSTICS_GUIDE": 1} if name == "water" else {"NB_CAUSTICS_DELTA": 1}
            if stage == "v4":
                flags["NB_CAUSTICS_CHAIN"] = 1
            nb(
                name,
                stage,
                "160,256,512",
                adaptive=0.02,
                binary=binary,
                NB_CAUSTICS_ADAPT=1,
                NB_DENOISER="quality",
                NB_CORE_AUX="selective",
                NB_DEBUG=1,
                NB_WAVEFRONT=1,
                **flags,
            )
        elif stage in ("focus", "focusDelta"):
            nb(
                name,
                stage,
                "112,144,192",
                3,
                binary="base" if stage == "focus" else "v3",
                adaptive=0.01,
                NB_CAUSTICS_DELTA=int(stage == "focusDelta"),
                NB_WAVEFRONT=1,
                NB_CORE_FOCUS=12,
                NB_CORE_AUX="selective",
                NB_DENOISER="quality",
            )
        elif stage == "bracket":
            assert name == "perfume_glass"
            cycles(name, "cyclesFine", "0.01", "320,384,448")
        elif stage == "replicate":
            assert name == "perfume_glass"
            for seed in (42, 171, 353):
                if seed != 42:
                    nb(name, "replica/classic" + str(seed), 128, 3, seed, binary="base", classic=True)
                for delta in [0, 1] if seed != 171 else [1, 0]:
                    nb(
                        name,
                        f"replica/d{delta}-{seed}",
                        144,
                        3,
                        seed,
                        adaptive=0.01,
                        NB_CAUSTICS_DELTA=delta,
                        NB_WAVEFRONT=1,
                        NB_CORE_FOCUS=12,
                        NB_CORE_AUX="selective",
                        NB_DENOISER="quality",
                    )
        elif stage == "confirm":
            for seed in (42, 171, 353):
                if seed != 42 and name != "perfume_glass":
                    nb(name, "replica/classic" + str(seed), 128, 3, seed, binary="base", classic=True)
                nb(
                    name,
                    f"replica/guard-{seed}",
                    160 if name != "water" else 192,
                    3,
                    seed,
                    adaptive=0.02,
                    NB_CAUSTICS_DELTA=1,
                    NB_CAUSTICS_ADAPT=1,
                    NB_CORE_AUX="selective",
                    NB_WAVEFRONT=1,
                    NB_DENOISER="quality",
                )
        elif stage == "confirmExtra":
            for seed in (42, 171, 353):
                nb(
                    name,
                    f"replica/extra-{seed}",
                    "176,192,224" if name == "perfume_glass" else "192,256",
                    3,
                    seed,
                    adaptive=0.02,
                    NB_CAUSTICS_DELTA=1,
                    NB_CAUSTICS_ADAPT=1,
                    NB_CORE_AUX="selective",
                    NB_WAVEFRONT=1,
                    NB_DENOISER="quality",
                )
        elif stage == "checkCycles":
            budgets = {"perfume_glass": "448,512", "water": "128,160", "whisky": "160,192", "ring": "160,192"}
            for seed in (171, 353):
                os.environ["BENCH_CYCLES_SEED"] = str(seed)
                try:
                    cycles(name, "replica/cycles" + str(seed), "0.01", budgets[name])
                finally:
                    os.environ.pop("BENCH_CYCLES_SEED", None)
        elif stage == "off":
            # The matched water setup still explicitly requests SHARP.
            nb(name, "probe/off", 128, 1, 42, den=False, dump=True, NB_WAVEFRONT=1)
        elif stage == "tests":
            test = max(
                (
                    x
                    for x in Path("target/release/deps").glob("neoblender_render-*")
                    if x.is_file() and os.access(x, os.X_OK)
                ),
                key=lambda x: x.stat().st_mtime,
            )
            guarded(
                work / "tests-mask.log", [test, "--ignored", "core_metal_caustic_mask", "--test-threads=1"]
            )
            guarded(work / "tests.log", [test, "--test-threads=1"])
            return
        elif stage == "check":
            check_patch(name)
        elif stage in ("cosine", "guide32", "guide16"):
            assert name == "water"
            nb(
                name,
                stage,
                "64,96,128,192,256",
                3,
                binary="short" if stage == "guide16" else "v3",
                NB_CAUSTICS_GUIDE=int(stage != "cosine"),
                NB_WAVEFRONT=1,
                NB_CORE_AUX="selective",
                NB_DENOISER="quality",
            )
        elif stage == "short":
            assert name == "water"
            for seed in (42, 171):
                nb(
                    name,
                    "probe/short" + str(seed),
                    128,
                    1,
                    seed,
                    den=False,
                    binary="short",
                    NB_CAUSTICS_GUIDE=1,
                    NB_WAVEFRONT=1,
                )
        elif stage == "guard":
            nb(
                name,
                stage,
                "128,160,256",
                3,
                adaptive=0.02,
                NB_CAUSTICS_DELTA=1,
                NB_CAUSTICS_GUIDE=int(name == "water"),
                NB_CAUSTICS_ADAPT=1,
                NB_CORE_AUX="selective",
                NB_WAVEFRONT=1,
                NB_DENOISER="quality",
            )
        elif stage == "fine":
            assert name in ("water", "whisky", "ring")
            cycles(name, "cyclesFine", "0.01", "96,160,192" if name != "ring" else "32,48,96,160")
        elif stage == "noguide":
            assert name == "water"
            nb(
                name,
                stage,
                "128,160,192,256",
                3,
                adaptive=0.02,
                NB_CAUSTICS_DELTA=1,
                NB_CAUSTICS_ADAPT=1,
                NB_CORE_AUX="selective",
                NB_WAVEFRONT=1,
                NB_DENOISER="quality",
            )
        elif stage == "raw":
            for seed in (42, 171):
                nb(
                    name,
                    "probe/test" + str(seed),
                    128,
                    1,
                    seed,
                    den=False,
                    dump=True,
                    binary="v3",
                    NB_CAUSTICS_GUIDE=1,
                    NB_CAUSTICS_DELTA=1,
                    NB_WAVEFRONT=1,
                )
        elif stage == "v1":
            nb(
                name,
                "v1",
                "160,256,512",
                adaptive=0.02,
                binary="v1",
                NB_CAUSTICS_ADAPT=1,
                NB_DENOISER="quality",
                NB_CORE_AUX="selective",
                NB_DEBUG=1,
                NB_WAVEFRONT=1,
            )
        elif stage == "control":
            for cutoff in ("0.02", "0.05"):
                cycles(name, "cycles" + cutoff, cutoff, "64,128,256")
        elif stage == "watercheck":
            nb(name, "sharp", 256, 1, den=True, binary="sharp")
        elif stage == "ref":
            reference(name)
        elif stage in ("0.01", "0.02", "0.05"):
            cycles(name, "cycles" + stage, stage, "64,128,256,512")
        elif stage == "probe":
            for seed in (42, 171):
                nb(
                    name,
                    "probe/raw" + str(seed),
                    128,
                    1,
                    seed,
                    den=False,
                    dump=True,
                    binary="base",
                    NB_WAVEFRONT=1,
                )
            nb(
                name,
                "probe/profile",
                8,
                3,
                den=False,
                binary="base",
                NB_WAVEFRONT=1,
                NB_PROFILE_PASSES=1,
                NB_DEBUG=1,
            )
        elif stage == "preview":
            nb(name, "preview", 32, 1, binary="base", NB_WAVEFRONT=1)
        elif stage == "prepare":
            export(name)
            reference(name)
        elif stage == "export":
            export(name)
        elif stage == "classic":
            nb(name, "classic", "64,128,256", binary="base", classic=True)
        else:
            raise ValueError(stage)


if __name__ == "__main__":
    with serial_worker():
        main(sys.argv[1], sys.argv[2:] or scenes)
