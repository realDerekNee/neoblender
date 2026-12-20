"""One FIFO applicant per line, multiple short foreground jobs per paired ticket."""

from pathlib import Path
import contextlib, sys, os, io, time, json, hashlib, shutil, datetime as dt
import slot, fifo10

root = Path.cwd().parent / ".nb-vol12"
prev = Path.cwd()
proof = root / "proof"
bins = root / "bin"
for loc in (proof, bins, root / "log"):
    loc.mkdir(parents=True, exist_ok=True)
quiet = slot.quiet
fifo10.install(root)
assert quiet.LOCK == root.parents[1] / ".gpu-bench.lock"
assert (prev / "bench/volume/v10/fifo10.py").samefile(fifo10.__file__)
os.environ["NB_BENCH_LOCK"] = str(quiet.LOCK)
deadline = dt.datetime.fromisoformat("2026-12-21T11:14:00+08:00").timestamp()


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def append(d):
    with (proof / "leases.jsonl").open("a") as o:
        print(json.dumps(dict(d, time=time.time(), pid=os.getpid())), file=o, flush=True)


@contextlib.contextmanager
def ticket(label, budget=110):
    assert 0 < budget <= 155
    if slot.stop.exists() or time.time() > deadline:
        raise SystemExit("end of window")
    start = time.time()
    with slot.lease.local_slot():
        while not slot.space(6):
            if time.time() > deadline:
                raise SystemExit("no space")
            time.sleep(10)
        slot.note("QUEUE", label)
        with quiet.prepared_pid() as candidate, slot.turn(candidate) as (holder, counters):
            assert quiet.owns(holder) and slot.space(6)
            t = time.monotonic()
            append(dict(op="grant", group=label, wait_s=time.time() - start))
            print("GRANT", label, flush=True)

            def execute(key, args, out, err, env, test=False, limit=55):
                assert time.time() < deadline and quiet.owns(holder)
                assert not out.exists(), out
                assert slot.space(5)
                assert 0 < limit <= 80
                left = budget - (time.monotonic() - t)
                assert left > 1, (key, left)
                e = {
                    k: v
                    for k, v in os.environ.items()
                    if not k.startswith(("NB_", "HB_", "BENCH_", "DENOISE", "SEED", "RAYON_"))
                }
                e.update(
                    RAYON_NUM_THREADS="3",
                    NB_BENCH_LOCK=str(quiet.LOCK),
                    NB_BENCH_MIN_DISK_MIB="5120",
                    NB_MIN_FREE_PERCENT="50",
                    NB_BENCH_STOP_ON_RESET="1",
                    NB_BENCH_TIMEOUT_S=str(limit),
                )
                e.update({k: str(v) for k, v in env.items()})
                data = io.StringIO()
                begin = time.monotonic()
                print("RUN", key, flush=True)
                with err.open("x") as efd, contextlib.redirect_stdout(data), contextlib.redirect_stderr(efd):
                    rc = quiet.run_locked(
                        list(map(str, args)), e, test, True, min(limit, left), holder, counters
                    )
                dur = time.monotonic() - begin
                out.write_text(data.getvalue())
                append(dict(op="child", group=label, key=key, wall_s=dur, rc=rc))
                print("EXIT", key, rc, round(dur, 4), flush=True)
                if rc in (76, 124, -6, -11, -9):
                    slot.stop.touch()
                if rc != 0:
                    raise RuntimeError((key, rc, err))
                assert quiet.owns(holder)
                return data.getvalue()

            try:
                yield execute
            finally:
                elapsed = time.monotonic() - t
                slot.note("RELEASE", label, round(elapsed, 3))
        append(dict(op="release", group=label, elapsed_s=time.monotonic() - t))
    print("RELEASED", label, flush=True)
    time.sleep(max(2, elapsed * 0.5))
