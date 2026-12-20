"""Run frozen 1080p references under a single shared lease, yielding often."""

from pathlib import Path
from contextlib import redirect_stderr, redirect_stdout
import os, time, io, sys, shutil
from rounds import prepare, quiet, key, names, frames, split, short_batches, lease, base, root, v, NextTurn

state = Path("target/vol6")
stop = state / "stop-refs"
logfile = state / "resources.log"


def plan():
    # Complete the A halves first. Alternate outer and inner frame positions for B.
    order = [1, 60, 31, 16, 46, 6, 56, 26, 41, 21, 51, 11]
    assert sorted(order) == [j for j in frames if j != 36]
    for count in (4, 8):
        for i in (sorted(order) if count == 4 else order):
            for name in names:
                k = key(name, i)
                d = root / "hero" / k
                path = d / "timings.jsonl"
                n = len(path.read_text().splitlines()) if path.exists() else 0
                if n < count:
                    yield k, count
                elif count == 8 and not (d / "holdout.png").exists():
                    split(k)


def room():
    mem = quiet.available_percent()
    disk = shutil.disk_usage(state).free / 2**30
    with logfile.open("a") as fd:
        print(time.strftime("%FT%T"), mem, round(disk, 2), file=fd)
    return mem >= 55 and disk >= 12.15


def run():
    lease.examples = base
    assert all((root / "hero" / key(n, i) / "scene.json").is_file() for i in frames for n in names)
    prepare()
    while not stop.exists():
        tasks = list(plan())
        if not tasks:
            print("all references complete")
            break
        if not room():
            print("headroom", time.strftime("%T"))
            time.sleep(20)
            continue
        with lease.local_slot():
            with quiet.prepared_pid() as candidate, quiet.guarded_turn(candidate) as (holder, counters):
                begin = time.monotonic()
                print("turn", time.strftime("%T"), len(tasks), flush=True)
                cooldown = 0

                def dispatch(args, log):
                    nonlocal cooldown
                    if stop.exists() or time.monotonic() - begin + cooldown >= 152:
                        raise NextTurn
                    if cooldown:
                        time.sleep(cooldown)
                    cooldown = 0
                    if stop.exists() or not room() or time.monotonic() - begin >= 152:
                        raise NextTurn
                    assert args[0] == lease.blender and args[8] == v / "batch_blender.py"
                    env = dict(
                        os.environ,
                        NB_MIN_FREE_PERCENT="50",
                        NB_BENCH_TIMEOUT_S="55",
                        NB_BENCH_STOP_ON_RESET="1",
                        RAYON_NUM_THREADS="4",
                    )
                    data = io.StringIO()
                    then = time.monotonic()
                    with log.open("a") as f, redirect_stdout(data), redirect_stderr(f):
                        rc = quiet.run_locked(list(map(str, args)), env, False, True, 55, holder, counters)
                        f.write(data.getvalue())
                    cooldown = max(1.8, 0.53 * (time.monotonic() - then))
                    if rc in (75, 77):
                        print("discard", rc, log)
                        raise NextTurn
                    if rc:
                        raise SystemExit(f"{rc}, see {log}")
                    return data.getvalue()

                try:
                    for k, count in tasks:
                        short_batches(k, count, dispatch)
                except NextTurn:
                    pass
            print("release", time.strftime("%T"), round(time.monotonic() - begin, 1))
            if cooldown:
                time.sleep(cooldown)
            elif not room():
                time.sleep(8)


if __name__ == "__main__":
    run()
