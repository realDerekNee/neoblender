"""Paired decomposition on a flat part of the bottle. Independent of display and OIDN."""

from film10 import *
from branches import native, cycles_pass
from review9 import dump
import numpy as np

dst = base / "split"
dst.mkdir(exist_ok=True)
x, y = 806, 717


def cy():
    p = dst / "cy.json"
    jobs = [
        ["perfume", x, y, 2048, seed, str(dst / f"cycles-{seed}.npz")]
        for seed in [4741 + 739 * i for i in range(6)]
    ]
    while todo := [r for r in jobs if not Path(r[-1]).is_file()]:
        p.write_text(json.dumps(todo))
        a, _ = slot.dispatch(
            [
                slot.lease.blender,
                "-b",
                "--factory-startup",
                "-Y",
                "-t",
                "3",
                "--python-exit-code",
                "1",
                "-P",
                slot.v / "linear_blender.py",
                "--",
                p,
            ],
            dst / "pass.log",
            min_disk=6,
            NB_BENCH_MIN_DISK_MIB="4096",
        )
        assert "FILM " in a
        print(a.split("FILM ")[-1][:90])


def cpu(tag):
    folder = dst / tag
    folder.mkdir(exist_ok=True)
    jobs = [
        (base.parent / "vol5/edition/perfume/035.nb", folder / f"n{spp}-{seed}", spp, seed, x, y, 12, 12)
        for seed in [3343 * i + 1237 for i in range(12)]
        for spp in (80, 512)
    ]
    exe = next((base / tag).glob("neoblender_render-*"))
    while todo := [r for r in jobs if not r[1].with_suffix(".glass.aov").exists()]:
        p = folder / "list"
        p.write_text("".join(" ".join(map(str, r)) + "\n" for r in todo))
        q = str(folder / "scratch")
        log, cost = slot.dispatch(
            [exe, "volume_branch_window", "--ignored", "--nocapture", "--test-threads=1"],
            folder / "driver.log",
            test=True,
            min_disk=6,
            NB_BENCH_MIN_DISK_MIB="4096",
            BENCH_REQUIRE_GPU="0",
            BENCH_DEVICE="cpu",
            NB_DUMP_AOV=q,
            NB_GLASS_SPLIT=q,
            NB_BRANCH_WINDOWS=str(p),
            NB_PROBE_CYCLES_JSON=str(get_scene("perfume")),
            DENOISE="0",
            RAYON_NUM_THREADS="2",
        )
        assert log.count("BRANCH ") == len(todo)
        print(len(todo), cost)


def stats():
    data = []
    for path in sorted(dst.glob("*.npz")) + sorted(dst.glob("*/*.glass.aov")):
        vis = path.suffix == ".npz"
        name, s = path.name.split(".")[0].split("-")
        a = (cycles_pass if vis else native)(path)
        for label, val in zip(["volume+diffuse", "glossy", "transmission", "all"], [*a, a.sum(0)]):
            data.append(
                dict(
                    build="cycles" if vis else path.parent.name,
                    spp=2048 if vis else int(name[1:]),
                    seed=int(s),
                    branch=label,
                    R=val[0],
                    G=val[1],
                    B=val[2],
                )
            )
    dump(dst / "paths.csv", data)
    for tag, n in dict.fromkeys((r["build"], r["spp"]) for r in data):
        print(tag, n)
        for key in ["volume+diffuse", "glossy", "transmission", "all"]:
            a = np.array(
                [[v[c] for c in "RGB"] for v in data if (v["build"], v["spp"], v["branch"]) == (tag, n, key)]
            )
            print(key, a.mean(0).round(6), (a.std(0, ddof=1) / np.sqrt(len(a))).round(6))


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        if tag == "cycles":
            cy()
        else:
            cpu(tag)
    stats()
