"""Only authored scene transport, no oracle. One FIFO ticket per short process."""

from pathlib import Path
import os, sys, json, hashlib
from formal9 import get_scene, no_switches
from run9 import order, slot, trial, tagbin
from fifo10 import install

base = Path("target/vol10")
install(base)
trial.base = base


def launch(args, log, **kw):
    no_switches()
    return slot.dispatch(
        [args[0], "--cycles", get_scene(log.parent.name), *args[1:]],
        log,
        min_disk=5,
        NB_BENCH_MIN_DISK_MIB="4096",
        **kw
    )


trial.dispatch = launch


def run(build, params):
    tag, n, top, minimum, size, *frames = params.split(",")
    source = base / build
    if build == "complete-r7":
        source = Path("target/vol9") / build
    assert tag.replace("-", "").isalnum() and n in ("perfume", "phone", "stage")
    assert 1 <= int(size) <= 4
    d = base / tag
    d.mkdir(exist_ok=True)
    for fn in ("volume_frames", "source"):
        f = d / fn
        if not f.exists():
            f.symlink_to(Path(os.path.relpath(source / fn, d)))
        assert f.samefile(source / fn)
    trial.run(tag, "study", n, int(top), int(minimum), int(size), list(map(int, frames)) or order)
    log = (d / "study" / n / "log.txt").read_text()
    assert "volume_frames authored transport:" in log and "metal wf" in log


if __name__ == "__main__":
    assert __debug__ and slot.turn.__name__ == "fifo"
    for job in sys.argv[2:]:
        run(sys.argv[1], job)
