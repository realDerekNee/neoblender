"""Negative controls and repeatability. Replay the same binary and seed
on the two volume shots with no partial-alpha glass. Verify pathwise equality
on CPU when the sample limit is zero, or all glass is fully covered.
"""

from run12 import *
from cross12 import cases, stages, output, image, rmse
from intervals import save
import numpy as np
import selection


def work(build):
    todo = [
        (name, engine) for name in ("phone", "stage") for engine in (build, "amounts")
    ]
    todo.extend((k, build) for k in ["opaque-alpha", "uncapped", "flat"])
    if (proof / f"flat-{build}.ok").exists():
        assert len(list((root / f"flat-{build}").glob("n-*.aov"))) == 64
        todo.remove(("flat", build))
    for i in range(12):
        if not todo:
            return
        try:
            with ticket(f"nulls-{build}-{i}", 134) as run:
                start = time.monotonic()
                while todo and time.monotonic() - start < 93:
                    name, engine = todo[0]
                    tag = f"null-{name}-{engine}" if name != "flat" else "flat-" + build
                    dest = root / tag
                    if not (dest / "ok").exists():
                        if name in ("phone", "stage"):
                            cfg, src = cases(name)
                            launch(
                                run,
                                tag,
                                [[36, "film", 256, 0]],
                                gpu=True,
                                build=engine,
                                source=src,
                                NB_PROBE_REGIONS=root / "cross-roi",
                                NB_PROBE_CYCLES_JSON=cfg,
                                NB_ADAPTIVE="off",
                            )
                        else:
                            count = 16 if name == "opaque-alpha" else 32
                            src = (
                                root / "opaque-alpha.nb"
                                if name == "opaque-alpha"
                                else scene(36)
                            )
                            cfg = {
                                "opaque-alpha": rna,
                                "uncapped": root / "limit.json",
                                "flat": root / "flat.json",
                            }[name]
                            rows = [
                                [36, f"n-{s}", 1024, s, 806, 717, 12, 12]
                                for s in (61001 + 1031 * j for j in range(count))
                            ]
                            launch(
                                run,
                                tag,
                                rows,
                                build=build,
                                source=src,
                                NB_PROBE_CYCLES_JSON=cfg,
                                NB_BRANCH_LEDGER=1,
                            )
                        (dest / "ok").write_text(sha(bins / engine / "test-core"))
                    todo.pop(0)
        except RuntimeError as exc:
            if not isinstance(exc.args[0], tuple) or exc.args[0][1] != 75:
                raise
            dest.rename(root / f"rejected-null-{os.getpid()}-{i}-{tag}")
    raise RuntimeError("Retry budget")


def score(build):
    records = []
    for name in ("phone", "stage"):
        ref = image(output / f"{name}-cycles-2048.png")
        for stage, ext in stages.items():
            for engine in ("amounts", build):
                p = root / f"null-{name}-{engine}" / ("film." + ext)
                dest = output / f"{name}-{engine}-again-{stage}.png"
                if not dest.exists():
                    shutil.move(p, dest)
                b = image(dest)
                for before in {engine, "amounts"}:
                    first = output / f"{name}-{before}-{stage}.png"
                    a = image(first)
                    records.append(
                        dict(
                            scene=name,
                            stage=stage,
                            before=before,
                            again=engine,
                            first_rmse=rmse(a, ref),
                            again_rmse=rmse(b, ref),
                            different=(a != b).any(2).sum(),
                            pair_rmse=rmse(a, b),
                            max_abs=abs(a.astype(int) - b).max(),
                            first_sha=sha(first),
                            again_sha=sha(dest),
                        )
                    )
    save(
        folder / f"proof/cross-repeat-{build}.csv",
        sorted(
            records, key=lambda x: (x["scene"], x["stage"], x["before"], x["again"])
        ),
    )
    hashes = []
    for name, count in (("uncapped", 32), ("opaque-alpha", 16)):
        d = root / f"null-{name}-{build}"
        for ext in ("aov", "glass.aov"):
            for seed in (61001 + 1031 * j for j in range(count)):
                f = f"n-{seed}.{ext}"
                a, b = [sha(p / f) for p in (root / name, d)]
                hashes.append(
                    dict(arm=name, seed=seed, ext=ext, base=a, new=b, equal=int(a == b))
                )
    save(folder / f"proof/null-{build}.csv", hashes)
    print("equal", sum(z["equal"] for z in hashes), "/", len(hashes))
    if build == "shared":
        selection.arms[build] = (build, build, {})
        selection.analyze()


if __name__ == "__main__":
    arm = sys.argv[2]
    if sys.argv[1] == "run":
        work(arm)
    score(arm)
