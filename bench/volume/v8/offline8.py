"""Untimed CPU-only tests, low priority, two worker threads. No Metal lease or device."""

import os, time, subprocess, sys, shutil
from pathlib import Path
from session8 import base, slot


def offline(args, log, test=False, **kw):
    while True:
        try:
            return attempt(args, log, test, **kw)
        except MemoryError:
            print("CPU window deferred on memory pressure", flush=True)
            time.sleep(10)


def attempt(args, log, test=False, **kw):
    if test:
        assert kw["BENCH_DEVICE"] == "cpu" and kw["BENCH_REQUIRE_GPU"] == "0"
        assert args[1] == "volume_branch_window" and "--ignored" in args and kw["DENOISE"] == "0"
    else:
        assert args[0] == slot.lease.blender and args[-3] == base / "cpu_passes.py"
    env = dict(os.environ, **kw)
    env.update(RAYON_NUM_THREADS="2", NB_DEVICE="cpu")
    while not slot.stop.exists():
        if slot.quiet.available_percent() >= 60 and shutil.disk_usage(".").free > 4 * 2**30:
            break
        time.sleep(1.2)
    if slot.stop.exists():
        raise SystemExit("paused")
    start = time.monotonic()
    with log.open("a") as f:
        proc = subprocess.Popen(
            ["nice", "-n", "14", *args], env=env, stdout=subprocess.PIPE, stderr=f, text=True
        )
        try:
            while True:
                try:
                    msg = proc.communicate(timeout=2)[0]
                    break
                except subprocess.TimeoutExpired:
                    if slot.quiet.available_percent() < 50:
                        raise MemoryError
                    if time.monotonic() - start > 90:
                        raise RuntimeError("CPU diagnostic resource limit")
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
        f.write(msg)
        if proc.returncode:
            raise RuntimeError("CPU error; see " + str(log))
    time.sleep(1.0)
    return msg, time.monotonic() - start


if __name__ == "__main__":
    import branches

    slot.dispatch = offline
    if sys.argv[1] == "cycles":
        # Narrow CPU-only crops, without touching GPU preferences.
        dest = base / "cpu-passes"
        dest.mkdir(exist_ok=True)
        src = (slot.v / "linear_blender.py").read_text()
        src = src[: src.index("    prefs =")] + src[src.index("    sc = bpy.context.scene") :]
        src = src.replace('c.device = "GPU"', 'c.device = "CPU"')
        src = src.replace(
            "    np.savez(target, data=data, names=names)",
            '    assert data.shape[2]==37 and c.device=="CPU" and (c.sample_clamp_indirect,c.blur_glossy,c.glossy_bounces)==(10,1,4)\n    np.savez(target, data=data, names=names)',
        )
        assert '"GPU"' not in src and "prefs" not in src
        # Skip the surrounding 10-pixel pad: no denoiser in the light-pass run.
        src = src.replace(" - 10 ", " ").replace(" + 22 ", " + 12 ").replace("(32, 32)", "(12, 12)")
        path = base / "cpu_passes.py"
        path.write_text(src)
        import json

        for j in range(int(sys.argv[2])):
            seed = 1057 + 10307 * j
            jobs = [
                [n, x, y, 1024, seed, str(dest / f"{n}-{seed}.npz")]
                for n, x, y in branches.zones
                if not (dest / f"{n}-{seed}.npz").exists()
            ]
            if not jobs:
                continue
            spec = dest / "manifest.json"
            spec.write_text(json.dumps(jobs))
            msg, duration = offline(
                [
                    slot.lease.blender,
                    "-b",
                    "--factory-startup",
                    "-t",
                    "2",
                    "--python-exit-code",
                    "1",
                    "-P",
                    path,
                    "--",
                    spec,
                ],
                dest / "cycles.log",
            )
            print(j, round(duration, 2), msg.split("FILM ")[-1][:95], flush=True)
        sys.exit(0)
    tag, count, *args = sys.argv[1:]
    branches.home = base / "cpu-passes"
    branches.home.mkdir(exist_ok=True)
    branches.cpu(tag, int(count), "legacy" in args)
    branches.compare([tag + ("-legacy" if "legacy" in args else "")])
