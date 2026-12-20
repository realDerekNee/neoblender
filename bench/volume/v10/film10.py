"""Only authored scene transport, no oracle. One FIFO ticket per short process."""

from pathlib import Path
import os, sys, json, hashlib
from formal9 import no_switches
from run9 import order, slot, trial
from fifo10 import install

base = Path("target/vol10")
install(base)
trial.base = base


def get_scene(n):
    p = base / "rna" / (n + ".json")
    cfg = json.loads(p.read_text())["cycles"]
    original = json.loads(Path("target/vol8/saved.json").read_text())[n]["cycles"]
    assert len(cfg) == 12 and all(original[k] == v for k, v in cfg.items()) and "use_light_tree" in cfg
    return p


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
    meta = json.loads((source / "binary.json").read_text())
    assert hashlib.sha256((source / "volume_frames").read_bytes()).hexdigest() == meta["binary"]
    assert meta["source"] == (source / "source").read_text().strip()
    assert tag.replace("-", "").isalnum() and n in ("perfume", "phone", "stage")
    assert 1 <= int(size) <= (4 if n == "perfume" else 7)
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
