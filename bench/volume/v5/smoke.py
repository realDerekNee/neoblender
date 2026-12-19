"""Paired quadrature, sample count and denoising checks on the fixed 12x12 peak."""

from pathlib import Path
import sys, shutil, csv
import numpy as np

v = Path(__file__).resolve().parent
base = Path("target/vol5")
d = base / "smoke"
d.mkdir(exist_ok=True)
steps = (12, 24, 32, 48, 64)


def render(update=False):
    from lease import run

    exe = Path((base / "fastbin").read_text())
    runner = d / exe.name
    shutil.copy2(exe, runner)
    src = (base / "film/stage/035.nb").read_text()
    assert src.count("smoke_steps=24") == 1
    for count in ([24] if update else steps):
        folder = d / ("edition" if update else str(count))
        folder.mkdir(exist_ok=True)
        f = folder / "stage.nb"
        f.write_text(src.replace("smoke_steps=24", f"smoke_steps={count}"))
        for mode, last in [("deep", 31), ("film", 15)]:
            if (mode == "film" and count != 24) or (folder / f"{mode}-{last}.aov").is_file():
                continue
            run(
                [runner, "volume_window_series", "--ignored", "--nocapture", "--test-threads=1"],
                folder / "test.log",
                NB_DUMP_AOV=str(folder / mode),
                NB_CROP_XY="182,74",
                NB_SMOKE_SERIES=mode,
                DENOISE="0",
                BENCH_DEVICE="gpu",
                NB_EVENT_SCENE=str(f),
            )
            assert (folder / f"{mode}-{last}.aov").is_file()
            print(count, mode, flush=True)


def cycles():
    from lease import run, root, blender

    for i in (0, 4):
        if all((d / f"border{k}.npy").exists() for k in range(i, i + 4)):
            continue
        run(
            [
                blender,
                "-b",
                "--factory-startup",
                "-t",
                4,
                "--python-exit-code",
                1,
                "--python",
                v / "smoke_blender.py",
                "--",
                root / "hero/stage/scene.json",
                d,
                i,
            ],
            d / "cycles.log",
        )
        print(i, flush=True)


def report(out):
    sys.path.insert(0, str(v.parent / "v4"))
    from spread import display, read

    rows = []

    def add(label, count, n, a, paired=None):
        assert np.isfinite(a).all() and a.shape[1:] == (12, 12, 3)
        vals = a.mean((1, 2), dtype=np.float64)[:, 0]
        row = dict(
            variant=label,
            steps=count,
            spp_per=n,
            batches=len(a),
            r_mean=vals.mean(),
            r_se=vals.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else None,
            raw_pixel_sd=(
                float(np.sqrt(a[:, :, :, 0].var(axis=0, ddof=1, dtype=np.float64).mean()))
                if len(a) > 1
                else None
            ),
            paired_delta=None,
            paired_se=None,
            display_r=display(a.mean(0))[0],
        )
        if paired is not None:
            det = vals - paired
            row.update(paired_delta=det.mean(), paired_se=det.std(ddof=1) / np.sqrt(len(a)))
        rows.append(row)
        return vals

    def load(count, mode="deep"):
        return np.array(
            [
                np.memmap(
                    d / str(count) / f"{mode}-{k}.aov", mode="r", offset=8, shape=(128, 128, 3), dtype="<f4"
                )[58:70, 58:70]
                for k in range(32 if mode == "deep" else 16)
            ]
        )

    cy = np.array([np.load(d / f"border{k}.npy")[42:54, 42:54] for k in range(8)])
    add("Cycles", None, 2048, cy)
    ck = add("native", 24, 512, load(24))
    for count in steps:
        if count != 24:
            add("native", count, 512, load(count), ck)
    film = load(24, "film")
    ck112 = add("native", 24, 112, film)
    add("film_seed_window", 24, 112, film[:1])
    if (d / "edition/film-15.aov").is_file():
        add("edition", 24, 512, load("edition"), ck)
        add("edition", 24, 112, load("edition", "film"), ck112)
        add("edition_seed_window", 24, 112, load("edition", "film")[:1])
        path = base / "edition/stage/035.png"
        if path.exists():
            rows.append(dict(variant="edition_full", display_r=read(path)[132:144, 240:252, 0].mean()))
    for name, p in [
        ("native_full", base / "film/stage/035.png"),
        ("cycles_full", Path("target/vol2/hero/stage/reference-2048.png")),
    ]:
        rows.append(dict(variant=name, display_r=read(p)[132:144, 240:252, 0].mean()))
    with (out / "beam.csv").open("w") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg == "cycles":
            cycles()
        elif arg == "update":
            render(True)
        elif arg == "render":
            render()
        else:
            report(Path(arg))
