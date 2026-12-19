"""Verify product outputs and the original volume probes after the physics port.
Use the same fixtures and runner. These captures never replace production times.
"""

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import os, io, sys, time, subprocess, shutil
import lease, movie
from formats import save, counts, glass
from references import base, v, names
from evidence import table, load
from sequence_report import digest

sys.path.insert(0, "bench/core")
import quiet

folder = base / "port-film"
expected = "3d6d358"


def build():
    subprocess.run(
        ["git", "diff", "--exit-code", expected, "--", "crates", "Cargo.toml", "Cargo.lock"], check=True
    )
    if not folder.exists():
        subprocess.run([sys.executable, v / "build.py", "release", "fastlib"], check=True)
        save(folder.name)
        binary = Path((base / "fastbin").read_text())
        shutil.copy2(binary, folder / binary.name)
        (folder / "revision").write_text(expected)
    assert (folder / "revision").read_text() == expected


def tasks(binary):
    for name, flags, mode in [
        ("all", [], "0"),
        ("physics", ["physics_", "--include-ignored"], "1"),
        ("mean", ["mean_check"], "0"),
    ]:
        yield name, [binary, *flags, "--test-threads=2"], dict(NB_PHYSICS_REFERENCE=mode, DENOISE="0")
    for name, device, wf in [("cpu", "cpu", "0"), ("wf", "gpu", "1"), ("fused", "gpu", "0")]:
        yield name, [binary, "infinite_render_probe", "--ignored", "--nocapture", "--test-threads=1"], dict(
            NB_DUMP_AOV=str(folder / name),
            BENCH_DEVICE=device,
            DENOISE="0",
            NB_WAVEFRONT=wf,
            NB_RENDER_CORE=wf,
        )
    for name in names:
        yield name, None, {}


def verify():
    build()
    (binary,) = folder.glob("neoblender_render-*")
    movie.examples = folder
    for_turn = [(n, a, k) for n, a, k in tasks(binary) if not (folder / (n + ".done")).exists()]
    while for_turn:
        with lease.local_slot():
            with quiet.prepared_pid() as candidate, quiet.guarded_turn(candidate) as (holder, counters):
                start = time.monotonic()
                last = 0

                def dispatch(args, log, **flags):
                    nonlocal last
                    assert args[0] in (binary, folder / "volume_frames")
                    is_test = args[0] == binary
                    env = dict(
                        os.environ,
                        NB_RENDER_CORE="1",
                        NB_WAVEFRONT="1",
                        NB_ADAPTIVE="0",
                        RAYON_NUM_THREADS="4",
                        NB_BENCH_STOP_ON_RESET="1",
                        NB_BENCH_TIMEOUT_S="55",
                        BENCH_REQUIRE_GPU="1",
                        NB_DENOISER="quality",
                        DENOISE="1",
                    )
                    env.update(flags)
                    buf = io.StringIO()
                    then = time.monotonic()
                    with log.open("a") as f, redirect_stdout(buf), redirect_stderr(f):
                        rc = quiet.run_locked(list(map(str, args)), env, is_test, True, 55, holder, counters)
                        f.write(buf.getvalue())
                    last = max(1.8, 0.53 * (time.monotonic() - then))
                    if rc:
                        raise SystemExit(f"{rc} see {log}")
                    return buf.getvalue()

                while for_turn and time.monotonic() - start + last < 65:
                    time.sleep(last)
                    last = 0
                    n, args, flags = for_turn.pop(0)
                    if args is not None:
                        data = dispatch(args, folder / (n + ".log"), **flags)
                        assert "test result: ok." in data and " 0 passed;" not in data
                        if n in ("cpu", "wf", "fused"):
                            assert data.count("CHECK ") == 7
                        print(n, data.strip().splitlines()[-1], flush=True)
                    else:
                        path = base / "edition" / n / "035.nb"
                        # Use the original parser, focus settings and timing breakdown.
                        movie.render(
                            folder / n,
                            [("035", path.read_text())],
                            counts.get(n, glass),
                            n == "phone",
                            minimum=80,
                            dispatch=dispatch,
                        )
                    (folder / (n + ".done")).write_text(expected)
            time.sleep(last)


def report(out):
    from PIL import Image
    import numpy as np

    rows = []
    for n in names:
        old, new = [base / d / n / "035.png" for d in ("edition", folder.name)]
        assert old.with_suffix(".nb").read_bytes() == new.with_suffix(".nb").read_bytes()
        a, b = [np.array(Image.open(p).convert("RGB"), dtype=np.int16) for p in (old, new)]
        d = abs(b - a)
        (cost,) = load(new.parent / "cost.jsonl")
        rows.append(
            dict(
                scene=n,
                frame=36,
                earlier_png=digest(old),
                after_png=digest(new),
                changed_px=(d.max(axis=2) > 0).sum(),
                over1_px=(d.max(axis=2) > 1).sum(),
                maximum=d.max(),
                mean=d.mean(),
                cold_ms=cost["total"],
            )
        )
    table(out / "port-outputs.csv", rows)
    cases = []
    for name in ("cpu", "wf", "fused"):
        for line in (folder / (name + ".log")).read_text().splitlines():
            if "CHECK " in line:
                k, r, g, b = line.split("CHECK ")[-1].split()
                cases.append(dict(device=name, case=k, r=r, g=g, b=b))
    assert len(cases) == 21
    table(out / "port-infinity.csv", cases)


if __name__ == "__main__":
    verify()
    report(Path(sys.argv[1]))
