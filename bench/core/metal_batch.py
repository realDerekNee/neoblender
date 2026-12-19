"""Bounded, serial Metal batches. Acquire once for several small related renders."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import quiet

BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"


def locked():
    assert int(Path(os.environ["NB_BENCH_LOCK"]).read_text()) == os.getppid()


def run_child(cmd, env, log):
    locked()
    with log.open("w") as f:
        result = subprocess.run(
            cmd, check=False, env=env, text=True, stdout=f, stderr=subprocess.STDOUT
        )
    data = log.read_text()
    if result.returncode or quiet.discard_reason(data):
        raise RuntimeError(
            f"{cmd[0]} failed ({result.returncode}) {quiet.discard_reason(data)} {data[-1100:]}"
        )
    locked()
    return data


def batch(dest, *worker_args):
    dest.mkdir(parents=True, exist_ok=True)
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("NB_", "HB_", "PHYS_"))
    }
    env["NB_BENCH_LOCK"] = str(quiet.LOCK)
    worker = [sys.executable, "-u", str(Path(sys.argv[0]).resolve()), *worker_args]
    receipt = dest / "lease.json"
    if receipt.exists():
        raise FileExistsError(receipt)
    with quiet.prepared_pid() as pid:
        code = quiet.run_guarded(worker, env, False, True, quiet.MAX_JOB_SECONDS, pid)
    if code:
        raise SystemExit(code)
    # Read the owner's completed entry. Its monotonic clock excludes queueing.
    trail = quiet.LOCK.with_name(
        ".renderer-core-" + quiet.LOCK.name.lstrip(".") + ".turn"
    )
    last = next(
        r.split()
        for r in reversed(trail.read_text().splitlines())
        if r.endswith(f" {os.getpid()}")
    )
    start, end, wall, holder = map(int, last)
    seconds = (end - start) * 1e-9
    assert 0 < seconds < 600
    receipt.write_text(
        json.dumps(
            {
                "seconds": seconds,
                "end_ns": wall,
                "holder": holder,
                "time": time.ctime(wall * 1e-9),
            },
            indent=2,
        )
    )
    print(receipt, round(seconds, 3), "seconds")


# Use the actual render-call clock. No EXR export or pixel readback in that clock.
ENABLE = """
    pref = bpy.context.preferences.addons['cycles'].preferences
    pref.compute_device_type = 'METAL'
    pref.get_devices()
    for dev in pref.devices:
        dev.use = dev.type == 'METAL'
    devices = [dev.name for dev in pref.devices if dev.use]
    assert devices and all(dev.type == 'METAL' for dev in pref.devices if dev.use)
    if hasattr(pref,'metalrt'):
        pref.metalrt = 'ON'
    s.cycles.device = 'GPU'
    s.render.use_persistent_data = True
"""
TIMED = """
    import time
    ms = []
    for i in range(4):
        t = time.perf_counter()
        result = bpy.ops.render.render(write_still=False)
        ms.append(1000*(time.perf_counter()-t))
        assert result == {'FINISHED'} and s.cycles.device == 'GPU'
    bpy.data.images['Render Result'].save_render(str(dest), scene=s)
"""
