"""One host FIFO ticket per experiment. All children inherit the verified lock."""

import sys
import signal
from pathlib import Path
from contextlib import contextmanager

p = Path(__file__).resolve().parent
t = p.parent / "round12"
r = p.parents[2] / ".experiment/r13"
v = r.parent / "r12"
sys.path.insert(0, str(t))
import common12 as common  # noqa: E402
from common12 import b  # noqa: E402
import run12 as run12  # noqa: E402

common.r, common.p = r, p
r.mkdir(exist_ok=True)


def alarm(*_):
    raise TimeoutError("240-second limit on one measurement")


@contextmanager
def measure(name):
    with common.master("R13-" + name) as (fd, meter):
        old = signal.signal(signal.SIGALRM, alarm)
        meter["deadline_s"] = 240
        signal.setitimer(signal.ITIMER_REAL, 240)
        try:
            yield fd, meter
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old)


def truth():
    # No changes to the frozen camera evaluator, shutter, frame index or denoiser.
    b.stock, b.r = v / "frozen", v
    assert b.digest(b.stock) == b.read(t / "freeze.json")["renderer"]
    d = v / "cloister"
    assert all(b.digest(d / k) == h for k, h in b.read(t / "inputs.json")["cloister"]["inputs"].items())
    folder = r / "cloister-ref256"
    folder.mkdir(exist_ok=True)
    old = b.read(t / "cloister-partial-references.json")["hashes"]
    assert len(old) == 8
    for name, h in old.items():
        src = v / "cloister-ref256" / name
        assert b.digest(src) == h
        if not (folder / name).exists():
            (folder / name).hardlink_to(src)
    jobs = []
    with measure("cloister-reference") as (fd, m):
        for i in (103, 134, 146, 187, 201, 229):
            sub = folder / str(i)
            sub.mkdir()
            for path in b.exact(fd, d, sub, i, 2, jobs, "truth", True):
                path.rename(folder / path.name)
            b.save(folder / "progress.json", jobs)
    new = {f.name: b.digest(f) for f in folder.glob("*.png")}
    assert len(new) == 20 and all(new[k] == h for k, h in old.items())
    b.save(
        p / "cloister-ref256.json", dict(previous=old, hashes=new, jobs=jobs, lock=m, exe=b.digest(b.stock))
    )
    print("Verified 20 frozen reference frames", flush=True)


if __name__ == "__main__":
    truth()
