"""Resume the immutable ledger under contention, without extending a render burst.

At most 105 s until the last child is launched, then the standard 55 s
process watchdog. Include idle intervals, even if no other job is waiting.
"""

from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
import os, io, sys, subprocess, time, json
import lease
from references import root, base, key, names, frames, short_batches, take, split, v

sys.path.insert(0, "bench/core")
import quiet


class NextTurn(Exception):
    pass


def prepare():
    # Resolve every missing export up front. The historical frame-36
    # sampling controls are checked separately in inputs.py.
    for i in frames:
        for n in names:
            if i == 36:
                continue
            k = key(n, i)
            d = root / "hero" / k
            ir = d / "scene.json"
            if not ir.exists() and i not in (1, 60):
                d.mkdir(parents=True, exist_ok=True)
                src = Path("target/vol4/film") / n / f"{i-1:03d}.nb"
                with ir.with_suffix(".tmp").open("wb") as fd:
                    subprocess.run(
                        [base / "volume_ir", src],
                        stdout=fd,
                        env=dict(os.environ, RAYON_NUM_THREADS="4"),
                        check=True,
                    )
                ir.with_suffix(".tmp").replace(ir)
            take(n, i, 0)
            assert ir.is_file()


def schedule():
    keys = [key(n, i) for i in frames if i != 36 for n in names]
    for count in (4, 8):
        for k in keys:
            folder = root / "hero" / k
            table = folder / "timings.jsonl"
            rows = table.read_text().splitlines() if table.is_file() else []
            if len(rows) < count:
                yield k, count
            elif count == 8 and not (folder / "holdout.png").is_file():
                split(k)


def finish(filenames):
    for k in filenames:
        split(k)


def main():
    assert (base / "volume_ir").is_file()
    lease.examples = base
    with lease.local_slot(), quiet.prepared_pid() as pid, quiet.guarded_turn(pid):
        prepare()
    collisions = 0
    while True:
        todo = list(schedule())
        if not todo:
            break
        done = []
        last = 0.0
        with lease.local_slot():
            with quiet.prepared_pid() as pid, quiet.guarded_turn(pid) as (holder, counters):
                start = time.monotonic()
                print("turn", time.strftime("%T"), len(todo), flush=True)

                def run(args, log):
                    nonlocal last, collisions
                    if time.monotonic() - start + last >= 105:
                        raise NextTurn
                    if last:
                        time.sleep(last)
                    last = 0.0
                    if time.monotonic() - start >= 105:
                        raise NextTurn
                    assert args[0] == lease.blender and args[8] == v / "batch_blender.py"
                    stdout = io.StringIO()
                    env = dict(
                        os.environ,
                        NB_BENCH_STOP_ON_RESET="1",
                        NB_BENCH_TIMEOUT_S="55",
                        RAYON_NUM_THREADS="4",
                        NB_DENOISER="quality",
                        DENOISE="1",
                    )
                    then = time.monotonic()
                    with log.open("a") as dest, redirect_stdout(stdout), redirect_stderr(dest):
                        result = quiet.run_locked(
                            list(map(str, args)), env, False, True, 55, holder, counters
                        )
                        dest.write(stdout.getvalue())
                    last = max(1.8, 0.53 * (time.monotonic() - then))
                    if result == 75:
                        collisions += 1
                        if collisions < 3:
                            raise NextTurn
                    if result:
                        raise SystemExit(f"{result}, see {log}")
                    collisions = 0
                    return stdout.getvalue()

                try:
                    for k, count in todo:
                        short_batches(k, count, run)
                        if count == 8:
                            done.append(k)
                except NextTurn:
                    pass
            print("released", time.strftime("%T"), round(time.monotonic() - start, 2), flush=True)
            if last:
                time.sleep(last)
        finish(done)
    assert (
        sum(1 for n in names for i in frames if (root / "hero" / key(n, i) / "holdout.png").is_file()) == 39
    )


if __name__ == "__main__":
    main()
