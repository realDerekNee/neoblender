"""Use an independent cap fixture, the original CPU paths, and unmodified
full-frame sampling, OIDN and reconstruction to test estimator changes."""

from run12 import *
from stages import win, imgs
from factorial import compact
from sheet import measure, score
from plates import arrange
from intervals import save
from measure import body
import sys


def check(run, build):
    for tail, tests, env, passed in [
        (
            "math",
            [
                "pathtracer::volume::",
                "pathtracer::transport::",
                "glass_split_routes_first_interface",
            ],
            {},
            34,
        ),
        (
            "white",
            ["--ignored", "physics_reference_tests"],
            dict(NB_RENDER_CORE=1, NB_WAVEFRONT=1, NB_PHYSICS_REFERENCE=1, DENOISE=0),
            9,
        ),
    ]:
        tag = build + "-" + tail
        out = run(
            tag,
            [bins / build / "test-core", "--test-threads=1", *tests],
            proof / (tag + ".out"),
            proof / (tag + ".err"),
            env,
            test=True,
            limit=10,
        )
        assert f"ok. {passed} passed" in out
    measure(run, refs / "single", [(build, tag, 0) for tag in ("cpu", "wave", "mega")])


def cpu(run, build):
    rows = [
        [36, f"n-{s}", 1024, s, 806, 717, 12, 12]
        for s in (61001 + 1031 * i for i in range(32))
    ]
    launch(run, build, rows, build=build, NB_BRANCH_LEDGER=1)


def clean(path):
    log = path / "stdout"
    return log.exists() and "1 passed" in log.read_text()


def recover(build):
    # Called only after run_locked returned, with no active children.
    for seed in (0, 8111, 13763, 23791):
        for f in (36, 16):
            d = root / f"{build}-{f}-{seed}"
            if clean(d) and (d / "film.samples").exists():
                compact(d, f, seed, build)


def resume(build, parts):
    assert set(parts) <= set("abcw")
    for attempt in range(12):
        recover(build)
        try:
            test(build, parts)
            return
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
            label, _, err = exc.args[0]
            d = Path(err).parent
            assert label.startswith(build) and d == root / label
            d.rename(root / f"rejected-{os.getpid()}-{attempt}-{label}")
            print(
                "Discarded",
                label,
                "after interference, requesting a fresh ticket.",
                flush=True,
            )
    raise RuntimeError("Retry budget exhausted")


def test(build, parts):
    config = root / "check-rois"
    config.write_text(
        "".join(" ".join(map(str, [k, *v])) + "\n" for k, v in win.items())
    )
    jobs = []
    with ticket(build + "-" + parts, 150) as run:
        if "s" in parts:
            check(run, build)
        if "c" in parts and not clean(root / build):
            cpu(run, build)
        for seed in (0, 8111, 13763, 23791):
            for f in (36, 16):
                if ("a" if seed in (0, 8111) else "b") not in parts:
                    continue
                label = f"{build}-{f}-{seed}"
                if (imgs / f"f{f}-{seed}-{build}-final.png").exists():
                    continue
                d = launch(
                    run,
                    label,
                    [[f, "film", 256, seed]],
                    gpu=True,
                    build=build,
                    NB_PROBE_REGIONS=config,
                    NB_ADAPTIVE="off",
                )
                jobs.append((d, f, seed, build))
        if "w" in parts:
            for i in range(3):
                s = 310087 + 1327 * i
                d = root / f"{build}wide{i}"
                if (d / "stdout").exists() and "1 passed" in (d / "stdout").read_text():
                    continue
                launch(
                    run,
                    d.name,
                    [[36, f"n-{s}", 256, s, *body]],
                    build=build,
                    NB_BRANCH_LEDGER=1,
                )
    if "s" in parts:
        score()
    for args in jobs:
        compact(*args)


def tiles(run, build):
    records = []
    for f, region, factor in [
        (16, "glint", 5),
        (36, "body", 2),
        (16, "lower", 2),
        (16, "left", 2),
    ]:
        rows = [
            [
                refs / f"F{f}.png",
                imgs / f"f{f}-0-fixed-{stage}.png",
                imgs / f"f{f}-0-{build}-{stage}.png",
            ]
            for stage in ["raw", "oidn", "final"]
        ]
        records += arrange(
            folder, f"{build}-{f}-{region}", win[region], rows, factor, run
        )
    save(folder / f"proof/{build}-tiles.csv", records)


if __name__ == "__main__":
    for parts in sys.argv[2:]:
        if parts == "plates":
            with ticket("tiles-" + sys.argv[1], 65) as r:
                tiles(r, sys.argv[1])
        elif "s" in parts:
            test(sys.argv[1], parts)
        else:
            resume(sys.argv[1], parts)
