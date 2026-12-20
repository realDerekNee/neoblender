"""Resume small finished-film jobs only. No full reference batches or float caches."""

from pathlib import Path
import sys
from run9 import align, base, slot, trial, render, order
import ladder
from capture9 import capture
import sampling9

normal = slot.dispatch


def bounded(args, log, **kw):
    # A single 1080p multilayer temporary EXR (removed after readback),
    # or at most three RGB frames. Extra headroom covers aborted jobs.
    assert log.resolve().is_relative_to(base.resolve())
    assert log.name in ("log", "log.txt", "blender.log", "cycles.log")
    assert not kw.get("pristine") and "min_disk" not in kw
    extra_mib = 384 if log.name == "cycles.log" else 256
    return normal(args, log, min_disk=(2304 + extra_mib) / 1024, NB_BENCH_MIN_DISK_MIB="2304", **kw)


def run(release, output):
    assert not slot.stop.exists()
    assert trial.dispatch is slot.dispatch and ladder.dispatch is slot.dispatch
    slot.dispatch = trial.dispatch = ladder.dispatch = bounded
    try:
        sampling9.body(release)
        sampling9.sample_image(release, output)
        for scene, cap in [("stage", 64)]:
            align(scene)
            for i in order:
                ladder.run([(scene, i, cap, 100)])
        render("glass80", base / release, "perfume", 1792, 80, 3, order)
        render("mini", base / release, "phone", 1024, 16, 3, order)
        for i in order:
            align("perfume")
            capture(80, 100, [i], tag="soft2048", size=1, focus=2048)
            for scene, cap in [("phone", 896), ("stage", 56)]:
                align(scene)
                ladder.run([(scene, i, cap, 100)])
        render("glass1280", base / release, "perfume", 1280, 80, 3, order)
        render("glass96", base / release, "perfume", 1792, 96, 3, order)
        align("perfume")
        capture(96, 100, order, tag="soft2048", size=1, focus=2048)
    finally:
        slot.dispatch = trial.dispatch = ladder.dispatch = normal


if __name__ == "__main__":
    run(sys.argv[1], Path(sys.argv[2]))
