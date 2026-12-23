"""Verified R7 transport. Old launches remain on their original binaries and ledgers."""

import json, sys, os, hashlib
from pathlib import Path
from run9 import align, base, slot, trial, render, order, here
import regression
import repeat9, windows
from evidence import table
from gate9 import native
from bounded9 import bounded

rna = base / "rna"
release = "formal"


def no_switches():
    for name in (
        "NB_LEGACY_TRANSPORT",
        "NB_CLAMP_INDIRECT",
        "NB_FILTER_GLOSSY",
        "NB_VOLUME_GLOSSY_LIMIT",
        "NB_PHYSICS_UNCLAMPED",
        "NB_PHYSICS_REFERENCE",
        "NB_CYCLES_BSDF",
    ):
        os.environ.pop(name, None)


def get_scene(n):
    path = rna / (n + ".json")
    settings = json.loads(path.read_text())["cycles"]
    saved = json.loads(Path("target/vol8/saved.json").read_text())[n]
    assert len(settings) == 11 and all(saved["cycles"][k] == v for k, v in settings.items())
    return path


def config():
    no_switches()
    log = base / "formal/rna.log"
    out, _ = slot.dispatch(
        [
            slot.lease.blender,
            "-b",
            "--factory-startup",
            "-Y",
            "-t",
            "2",
            "--python-exit-code",
            "1",
            "--python",
            here / "rna9.py",
            "--",
            rna,
        ],
        log,
        min_disk=3,
        NB_BENCH_MIN_DISK_MIB="2304",
    )
    assert "R7 six volume overrides OK" in out
    for n in ["perfume", "phone", "stage", "crescent"]:
        get_scene(n)
    print("R7 RNA verified on all frames")


def tests():
    no_switches()
    for mode in ["normal", "metal"]:
        regression.run(release, mode)


def shoot(tag, n, spp, minimum, num, indices):
    def launch(args, log, **extra):
        no_switches()
        assert Path(args[0]).name == "volume_frames"
        return bounded([args[0], "--cycles", get_scene(n), *args[1:]], log, **extra)

    trial.dispatch = launch
    try:
        render("rna-" + tag, base / release, n, spp, minimum, num, indices or order)
    finally:
        trial.dispatch = slot.dispatch
    folder = base / ("rna-" + tag) / "study" / n
    assert "volume_frames authored transport:" in (folder / "log.txt").read_text()
    print(native(n, folder)[0])


def sampling(out):
    import sweep9, sampling9

    dest = Path(out)
    (dest / "proof").mkdir(exist_ok=True, parents=True)
    regular = slot.dispatch

    def probe(args, log, **kw):
        no_switches()
        return regular(
            args,
            log,
            NB_PROBE_CYCLES_JSON=str(get_scene("perfume")),
            min_disk=3,
            NB_BENCH_MIN_DISK_MIB="2304",
            **kw,
        )

    slot.dispatch = probe
    try:
        sweep9.sweep(release, 80, [1280, 1536, 1792, 2048])
        sampling9.body(release)
        sampling9.sample_image(release, dest)
    finally:
        slot.dispatch = regular


def repeat():
    d = base / "formal24"
    d.mkdir(exist_ok=True)
    for f in [*list((base / release).glob("neoblender_render-*")), base / release / "source"]:
        dst = d / f.name
        if not dst.exists():
            dst.symlink_to(Path(os.path.relpath(f, d)))
        assert dst.samefile(f)
    windows.points = windows.points[1:2]
    windows.seeds = [1237 + 3343 * j for j in range(16, 40)]
    no_switches()

    def job(args, log, **kw):
        return slot.dispatch(
            args,
            log,
            NB_PROBE_CYCLES_JSON=str(get_scene("crescent")),
            min_disk=3,
            NB_BENCH_MIN_DISK_MIB="2304",
            **kw,
        )

    windows.dispatch = job
    windows.run("formal24")
    table(base / "formal24.csv", repeat9.stats(["control", "formal24"], 24, 16))


if __name__ == "__main__":
    for x in sys.argv[1:]:
        if x == "settings":
            config()
        elif x == "tests":
            tests()
        elif x.startswith("sampling="):
            sampling(x.split("=", 1)[1])
        elif x == "seeds":
            repeat()
        else:
            tag, n, a, b, size, *idx = x.split(",")
            assert 0 < int(size) <= 3
            shoot(tag, n, int(a), int(b), int(size), list(map(int, idx)))
