"""Run a candidate compiled separately, compare identical seeds, keep all output
separate from stock. Reject on a worse body even if the small fixture matches."""

from run12 import *
from stages import win, imgs
from factorial import compact
from intervals import load, save, welch
from plates import arrange
import numpy as np


def job():
    config = root / "candidate-rois"
    config.write_text(
        "".join(" ".join(map(str, [k, *v])) + "\n" for k, v in win.items())
    )
    jobs = []
    with ticket("material", 145) as run:
        build = "isolated"
        name = "material-check"
        tests = [
            "pathtracer::volume::",
            "pathtracer::transport::",
            "glass_split_routes_first_interface",
        ]
        check = run(
            name,
            [bins / build / "test-core", "--test-threads=1", *tests],
            proof / (name + ".out"),
            proof / (name + ".err"),
            {},
            test=True,
            limit=8,
        )
        assert "surface_light_clamps_before_marginalizing_alpha ... ok" in check
        furnace = run(
            "isolated-furnace",
            [
                bins / build / "test-core",
                "--test-threads=1",
                "--ignored",
                "physics_reference_tests",
            ],
            proof / "isolated-furnace.out",
            proof / "isolated-furnace.err",
            dict(NB_RENDER_CORE=1, NB_WAVEFRONT=1, NB_PHYSICS_REFERENCE=1, DENOISE=0),
            test=True,
            limit=8,
        )
        assert "ok. 9 passed" in furnace
        rows = [
            [36, f"n-{s}", 1024, s, 806, 717, 12, 12]
            for s in (61001 + 1031 * i for i in range(32))
        ]
        launch(run, "isolated", rows, build=build, NB_BRANCH_LEDGER=1)
        for seed in (0, 8111, 13763, 23791):
            for f in (36, 16):
                d = launch(
                    run,
                    f"mat-{f}-{seed}",
                    [[f, "film", 256, seed]],
                    gpu=True,
                    build=build,
                    NB_PROBE_REGIONS=config,
                    NB_ADAPTIVE="off",
                )
                jobs.append((d, f, seed, "material"))
        records = []
        for f, region, factor in [(16, "glint", 5), (36, "body", 2)]:
            rows = [
                [
                    refs / f"F{f}.png",
                    imgs / f"f{f}-0-fixed-{stage}.png",
                    root / f"mat-{f}-0" / file,
                ]
                for stage, file in [("raw", "film.raw.png"), ("final", "film.png")]
            ]
            # Working files live in a sibling folder. Archive before comparing pixels.
            for row in rows:
                source = row[-1]
                name = "raw" if "raw" in source.name else "final"
                row[-1] = imgs / f"f{f}-0-material-{name}.png"
                assert not row[-1].exists()
                shutil.copyfile(source, row[-1])
            records += arrange(
                folder, f"candidate-{f}-{region}", win[region], rows, factor, run
            )
        save(folder / "proof/candidate-tiles.csv", records)
    for args in jobs:
        compact(*args)


def report(mode="material"):
    a = folder / "proof"
    rows = load(a / "stage-seeds.csv")
    ans = []
    for f in ("16", "36"):
        for name in win:
            for stage in ("raw", "oidn", "final"):
                for metric in ["dR", "dG", "dB", "rmse", "col", "hf_error"]:

                    def extract(arm):
                        return {
                            x["seed"]: float(x[metric])
                            for x in rows
                            if (x["mode"], x["region"], x["stage"], x["frame"])
                            == (arm, name, stage, f)
                        }

                    old = extract("fixed")
                    new = extract(mode)
                    seeds = sorted(old.keys() & new.keys())
                    if len(seeds) < 2:
                        continue
                    b, c = [np.array([d[k] for k in seeds]) for d in (old, new)]
                    ans.append(
                        dict(
                            frame=f,
                            region=name,
                            stage=stage,
                            metric=metric,
                            n=len(seeds),
                            base=b.mean(),
                            candidate=c.mean(),
                            **welch(c - b),
                        )
                    )
    if ans:
        save(
            a / ("candidate.csv" if mode == "material" else mode + "-comparison.csv"),
            ans,
        )


if __name__ == "__main__":
    if sys.argv[1] == "run":
        job()
    else:
        report()
        report("marginal")
        report("shared")
