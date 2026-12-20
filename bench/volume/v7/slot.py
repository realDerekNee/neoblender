"""One local applicant. The GPU lease ends as soon as its one short process exits."""

from contextlib import redirect_stderr, redirect_stdout, contextmanager, closing
import select
from pathlib import Path
import sys, os, io, shutil, time
import lease

sys.path.append("bench/core")
import quiet

base = Path("target/vol7")
v = Path("bench/volume/v7")
stop = base / "stop"


def note(*a):
    with (base / "slots.log").open("a") as f:
        print(time.strftime("%FT%T"), os.getpid(), *a, file=f, flush=True)


def space(limit):
    mem = quiet.available_percent()
    disk = shutil.disk_usage(base).free / 2**30
    note("CHECK", mem, round(disk, 3))
    return mem >= 55 and disk >= limit


@contextmanager
def turn(file):
    """One applicant, using the core's locked PID, ownership and preflights.

    A waiting caller can be cancelled without taking a turn. A vnode event
    only permits a single non-replacing link attempt. Never sleep holding the
    shared name, or unlink a name which is not our own PID and inode.
    """
    last = None
    src = file.name
    dst = str(quiet.LOCK)
    with closing(select.kqueue()) as watcher:
        busy = quiet.competing()
        while not stop.exists():
            if not busy:
                with quiet.lease(file) as holder:
                    counters = {}
                    if holder is not None and not quiet.competing(counters=counters) and quiet.owns(holder):
                        yield holder, counters
                        return
            if last != busy:
                print("waiting", busy, file=sys.stderr, flush=True)
                last = busy
            acquired = False
            try:
                try:
                    with quiet.LOCK.open("rb") as owner:
                        event = select.kevent(
                            owner.fileno(),
                            filter=select.KQ_FILTER_VNODE,
                            flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT,
                            fflags=select.KQ_NOTE_DELETE | select.KQ_NOTE_RENAME | select.KQ_NOTE_LINK,
                        )
                        watcher.control([event], 0, 0)
                        if os.path.samestat(os.fstat(owner.fileno()), quiet.LOCK.stat()):
                            if watcher.control(None, 1, 1.0):
                                # Same atomic publication as quiet.lease(), while
                                # the old read-only descriptor is still open.
                                try:
                                    os.link(src, dst)
                                    acquired = True
                                except FileExistsError:
                                    pass
                except FileNotFoundError:
                    time.sleep(0.05)
                except OSError:
                    time.sleep(1)
                if acquired:
                    counters = {}
                    if not stop.exists() and not quiet.competing(counters=counters) and quiet.owns(file):
                        yield file, counters
                        return
            finally:
                if acquired and quiet.owns(file):
                    quiet.LOCK.unlink()
            busy = quiet.competing()
    raise SystemExit("queue paused")


def dispatch(args, log, test=False, min_disk=8.25, pristine=False, **kwargs):
    env = (
        dict(os.environ)
        if pristine
        else dict(
            os.environ,
            NB_RENDER_CORE="1",
            NB_WAVEFRONT="1",
            NB_ADAPTIVE="0",
            NB_DENOISER="quality",
            RAYON_NUM_THREADS="4",
            BENCH_REQUIRE_GPU="1",
        )
    )
    env.update(kwargs)
    env.update(NB_MIN_FREE_PERCENT="50", NB_BENCH_STOP_ON_RESET="1", NB_BENCH_TIMEOUT_S="55")
    with lease.local_slot():
        while not stop.exists():
            if not space(min_disk):
                time.sleep(12)
                continue
            note("QUEUE", log)
            with quiet.prepared_pid() as candidate, turn(candidate) as (holder, counters):
                if stop.exists():
                    break
                if not space(min_disk):
                    continue
                buf = io.StringIO()
                note("START", log)
                start = time.monotonic()
                with log.open("a") as fd, redirect_stdout(buf), redirect_stderr(fd):
                    rc = quiet.run_locked(list(map(str, args)), env, test, True, 55, holder, counters)
                elapsed = time.monotonic() - start
            note("RELEASE", log, rc, round(elapsed, 3))
            with log.open("a") as fd:
                fd.write(buf.getvalue())
            if rc not in (0, 75, 77):
                stop.touch()
                raise SystemExit(f"Guard halted: {rc}, {log}")
            time.sleep(max(1.8, elapsed * 0.53))
            if rc == 0:
                return buf.getvalue(), elapsed
    raise SystemExit("queue paused")
