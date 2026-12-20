"""Keep one applicant on the shared Metal queue and retain separate build snapshots."""

from contextlib import redirect_stderr, redirect_stdout
import json, io, os, sys, time, subprocess, shutil, re, hashlib
from pathlib import Path
from lease import local_slot
from references import names, frames, base as last
from formats import counts, glass, batch
from evidence import load
from convergence import points
import movie

sys.path.insert(0, "bench/core")
import quiet

base = Path("target/vol6")
renderer = Path("crates/neoblender-render/src")
original = last / "edition"
seeds = (1789, 8737)
extra = (6131, 23017)


def stamp():
    h = hashlib.sha256()
    for f in ("pathtracer.rs", "metal_pt.metal", "metal_pt.rs", "pathtracer/volume.rs"):
        h.update((renderer / f).read_bytes())
    return h.hexdigest()


def build(d):
    with local_slot():
        assert not (d / "source").exists()
        pre = stamp()
        target = (d / "cargo").resolve()
        env = dict(
            os.environ,
            CARGO_TARGET_DIR=str(target),
            CARGO_PROFILE_RELEASE_LTO="false",
            CARGO_PROFILE_RELEASE_CODEGEN_UNITS="8",
        )
        flags = ["--release", "--offline", "--locked", "-j", "2", "-p", "neoblender-render"]
        p = subprocess.run(
            ["cargo", "test", *flags, "--lib", "--no-run"], text=True, stderr=subprocess.PIPE, env=env
        )
        print(p.stderr[-1500:], flush=True)
        p.check_returncode()
        exe = Path(re.search(r"Executable unittests .*? \((.+)\)", p.stderr)[1])
        assert b"study_glass_energy" not in exe.read_bytes()
        shutil.copy2(exe, d / exe.name)
        subprocess.run(
            [
                "cargo",
                "build",
                *flags,
                "--example",
                "volume_frames",
                "--example",
                "gpu_bench",
                "--example",
                "volume_ir",
            ],
            env=env,
            check=True,
        )
        for k in ("volume_frames", "gpu_bench", "volume_ir"):
            shutil.copy2(target / "release/examples" / k, d / k)
        assert stamp() == pre
        (d / "source").write_text(pre)


def dispatch(args, log, **extra):
    global holder, counters, last_time, started
    if time.monotonic() - started + last_time > 105:
        raise StopTurn
    time.sleep(last_time)
    last_time = 0.0
    if time.monotonic() - started > 105:
        raise StopTurn
    env = dict(
        os.environ,
        NB_DENOISER="quality",
        DENOISE="1",
        NB_RENDER_CORE="1",
        NB_WAVEFRONT="1",
        NB_ADAPTIVE="0",
        RAYON_NUM_THREADS="4",
        NB_BENCH_STOP_ON_RESET="1",
        NB_BENCH_TIMEOUT_S="55",
        NB_MIN_FREE_PERCENT="50",
        BENCH_REQUIRE_GPU="1",
    )
    env.update(extra)
    assert Path(args[0]).parent in (d, base / "edge-study")
    is_test = Path(args[0]).name.startswith("neoblender_render-")
    assert is_test or Path(args[0]).name in ("volume_frames", "gpu_bench")
    fp = io.StringIO()
    then = time.monotonic()
    with log.open("a") as fd, redirect_stdout(fp), redirect_stderr(fd):
        rc = quiet.run_locked(list(map(str, args)), env, is_test, True, 55, holder, counters)
        fd.write(fp.getvalue())
    last_time = max(1.8, (time.monotonic() - then) * 0.53)
    if rc in (75, 77):
        print("discard", rc, log)
        raise StopTurn
    if rc:
        raise SystemExit(f"{rc} see {log}")
    if Path(args[0]).name == "volume_frames":
        elapsed = time.monotonic() - then
        frames_in_call = [int(Path(k).stem) + 1 for k in args[3:]]
        # A stricter second denominator. Includes process launch, preflight,
        # setup, image writes, teardown and the guard polling interval.
        with (log.parent / "process.jsonl").open("a") as f:
            print(json.dumps(dict(frames=frames_in_call, seconds=elapsed)), file=f)
    return fp.getvalue()


def snapshot(n, f=36):
    return (original / n / f"{f-1:03d}.nb").read_text()


def run_group(kind):
    (exe,) = d.glob("neoblender_render-*")
    movie.examples = d
    if kind in ("suite", "physics", "volume", "fused-fog", "fog"):
        log = d / (kind + ".txt")
        flags, env = {
            "suite": ([], {}),
            "physics": (["physics_", "--include-ignored"], dict(NB_PHYSICS_REFERENCE="1")),
            "fog": (
                ["emitter_in_fog_respects_transport_preset", "--ignored", "--nocapture"],
                dict(NB_DUMP_AOV=str(d / "emitter-wf"), NB_PHYSICS_REFERENCE="1"),
            ),
            "volume": (["pathtracer::volume::"], {}),
            "fused-fog": (
                ["emitter_in_fog_respects_transport_preset", "--ignored", "--nocapture"],
                dict(
                    NB_DUMP_AOV=str(d / "emitter"),
                    NB_PHYSICS_REFERENCE="1",
                    NB_WAVEFRONT="0",
                    NB_RENDER_CORE="0",
                ),
            ),
        }[kind]
        out = dispatch([exe, *flags, "--test-threads=2"], log, DENOISE="0", **env)
        print(kind, out.strip().splitlines()[-1])
        assert "test result: ok." in out and re.search(r"ok\. [1-9][0-9]* passed", out)
    elif kind == "edges":
        (probe,) = (base / "edge-study").glob("neoblender_render-*")
        for name in ("perfume", "rose_feet"):
            x, y, _ = points[name]
            path = d / f"edges-{name}"
            if path.with_suffix(".ok").exists():
                continue
            data = dispatch(
                [probe, "study_glass_energy", "--ignored", "--nocapture", "--test-threads=1"],
                path.with_suffix(".txt"),
                DENOISE="0",
                BENCH_DEVICE="cpu",
                RAYON_NUM_THREADS="3",
                N_STUDY="4096",
                STUDY_MODES="0,32,96",
                STUDY_CASES=f"{name},{x},{y}",
                NB_DUMP_AOV=str(path),
            )
            assert "1 passed" in data
            print(data, flush=True)
            path.with_suffix(".ok").touch()
    elif kind in ("study", "pair", "fused"):
        items = {
            "study": ["rose_feet", "crescent", "perfume", "kite", "lantern"],
            "pair": ["rose_feet", "crescent"],
            "fused": ["rose_feet"],
        }[kind]
        for n in items:
            folder = d / ("fusion" if kind == "fused" else "raw") / n
            folder.mkdir(parents=True, exist_ok=True)
            if (folder / "ok").exists():
                continue
            x, y, _ = points[n]
            wf = str(int(kind != "fused"))
            data = dispatch(
                [exe, "volume_window_series", "--ignored", "--nocapture", "--test-threads=1"],
                folder / "log",
                DENOISE="0",
                NB_RENDER_CORE=wf,
                NB_WAVEFRONT=wf,
                BENCH_DEVICE="gpu",
                NB_EVENT_SCENE=str(original / n / "035.nb"),
                NB_CROP_XY=f"{x-58},{min(952,y-58)}",
                NB_DUMP_AOV=str(folder / "series"),
            )
            assert "1 passed" in data and (folder / "series-3.aov").exists()
            (folder / "ok").touch()
            print(kind, n, flush=True)
    elif kind in ("fold", "extra", "wall"):
        n = "perfume" if kind == "wall" else "crescent"
        for seed in extra if kind == "extra" else seeds:
            folder = d / str(seed) / n
            folder.mkdir(exist_ok=True, parents=True)
            if (folder / "ok").exists():
                continue
            data = dispatch(
                [d / "gpu_bench", "still", original / n / "035.nb", 1920, 1080, glass, 1, folder],
                folder / "trace.log",
                SEED=str(seed),
            )
            assert '"device":"metal"' in data and '"denoiser":"oidn-quality-metal"' in data
            (folder / "ok").touch()
            print(n, seed, "ok", flush=True)
    elif kind == "source":
        from inputs import collect
        from evidence import table

        rows = collect()
        assert len(rows) == 44
        table(d / "inputs.csv", rows)
    elif kind == "replay":
        import replay

        folder = d / "replay"
        folder.mkdir(exist_ok=True)
        for src in (last / "rays").glob("*"):
            if src.suffix in (".rays", ".aov"):
                shutil.copy2(src, folder / src.name)
        assert len(list(folder.glob("*.rays"))) == 8
        data = dispatch(
            [exe, "consume_forward_rays", "--ignored", "--nocapture", "--test-threads=1"],
            d / "events.log",
            NB_EVENT_FOLDER=str(d / "replay"),
            BENCH_DEVICE="cpu",
            DENOISE="0",
        )
        assert "1 passed" in data
        totals, details = [], []
        replay.folder = folder
        for path in sorted(folder.glob("*.rays")):
            replay.replay(path.stem, details, totals)
        replay.table(d / "events.csv", totals)
        replay.table(d / "routes.csv", details)
    else:
        assert kind in (*names, "rose_feet", "crescent", "lantern", "kite")
        folder = d / kind
        ledger = folder / "cost.jsonl"
        prev = load(ledger) if ledger.exists() else []
        present = {int(x["name"]) + 1 for x in prev}
        assert len(present) == len(prev)
        needed = [i for i in (frames if kind in names else (36,)) if i not in present]
        count = batch.get(kind, 1)
        for j in range(0, len(needed), count):
            items = [(f"{f-1:03d}", snapshot(kind, f)) for f in needed[j : j + count]]
            movie.render(
                folder, items, counts.get(kind, glass), kind == "phone", minimum=80, dispatch=dispatch
            )


class StopTurn(Exception):
    pass


if __name__ == "__main__":
    d = base / sys.argv[1]
    d.mkdir(exist_ok=True)
    queue = sys.argv[2:]
    if queue[0] == "build":
        build(d)
        queue.pop(0)
    assert (d / "source").exists()
    while queue:
        if quiet.available_percent() < 55:
            time.sleep(15)
            continue
        with local_slot():
            with quiet.prepared_pid() as candidate, quiet.guarded_turn(candidate) as (holder, counters):
                started = time.monotonic()
                last_time = 0.0
                print("start", time.strftime("%T"), queue, flush=True)
                try:
                    while queue:
                        run_group(queue[0])
                        queue.pop(0)
                except StopTurn:
                    pass
            print("release", time.strftime("%T"), round(time.monotonic() - started, 1))
            time.sleep(last_time)
