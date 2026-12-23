"""Probe persistent highlight discrepancies with equal raw sample counts.
Full-film coordinates are retained. These windows do not enter any timing
or blind scores. Cycles controls use 96x96 border renders.
"""

from references import base, root, v
from pathlib import Path
import sys, shutil
import numpy as np
from lease import run, blender
from audit import rgb
from PIL import Image
from evidence import table

points = {
    "rose_feet": (1320, 852, 1),
    "stage": (240, 132, 0),
    "perfume": (696, 384, 0),
    "crescent": (792, 732, 0),
    "lantern": (948, 852, 2),
    "kite": (396, 1068, 0),
}
target = base / "converge"


def run_series():
    target.mkdir(exist_ok=True)
    exe = Path((base / "fastbin").read_text())
    runner = target / exe.name
    shutil.copy2(exe, runner)
    for n, (x, y, ch) in points.items():
        d = target / n
        d.mkdir(exist_ok=True)
        if (d / "series-3.aov").exists():
            continue
        log = run(
            [runner, "volume_window_series", "--ignored", "--nocapture", "--test-threads=1"],
            d / "check.log",
            DENOISE="0",
            BENCH_DEVICE="gpu",
            NB_EVENT_SCENE=str(base / "film" / n / "035.nb"),
            NB_CROP_XY=f"{x-58},{min(y-58,952)}",
            NB_DUMP_AOV=str(d / "series"),
        )
        print(n, log.strip().splitlines()[-1], flush=True)


def control():
    for n in ("rose_feet", "stage", "crescent"):
        x, y, ch = points[n]
        d = target / n
        d.mkdir(exist_ok=True, parents=True)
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
                v.parent / "v3/probe_blender.py",
                "--",
                root / "hero" / n / "scene.json",
                d,
                1920,
                768,
                x - 42,
                y - 42,
            ],
            d / "controls.log",
        )
        print(n, flush=True)


def report(out):
    rows = []
    controls = []
    for n, (x, y, ch) in points.items():
        d = target / n
        folder = root / "hero" / n
        if not (d / "series-3.aov").exists():
            continue
        raw = np.array(
            [
                np.memmap(d / f"series-{k}.aov", mode="r", offset=8, shape=(128, 128, 3), dtype="<f4")
                for k in range(4)
            ]
        )
        assert np.isfinite(raw).all()
        cy = [np.load(folder / f"sample{k:03d}.npy", mmap_mode="r")[::-1] for k in range(8)]
        native = rgb(base / "film" / n / "035.png")
        reference = rgb(folder / "reference-2048.png")
        for rad in (0, 12, 36):
            sy = max(58, y - 952)
            crop = np.s_[max(y - rad, 0) : min(y + 12 + rad, 1080), x - rad : x + 12 + rad]
            a = raw[:, sy - rad : min(128, sy + 12 + rad), 58 - rad : 70 + rad]
            b = np.array([c[crop] for c in cy])
            assert a.shape[1:] == b.shape[1:]
            ma, mb = [im.mean((1, 2), dtype=np.float64) for im in (a, b)]
            for j in range(3):
                aa, bb = ma[:, j], mb[:, j]
                se = np.sqrt(aa.var(ddof=1) / 4 + bb.var(ddof=1) / 8)
                rows.append(
                    dict(
                        scene=n,
                        x=x,
                        y=y,
                        radius=rad,
                        channel="RGB"[j],
                        selected=j == ch,
                        native=aa.mean(),
                        cycles=bb.mean(),
                        net=aa.mean() - bb.mean(),
                        bias_pct=100 * (aa.mean() / bb.mean() - 1),
                        sd_of_difference=se,
                        native_per_batch_sd=aa.std(ddof=1),
                        cycles_per_batch_sd=bb.std(ddof=1),
                        final_code_shift=(native[crop] - reference[crop])[:, :, j].mean(),
                    )
                )
                if rad == 0 and j == ch:
                    print(n, aa.mean(), bb.mean(), aa.mean() - bb.mean(), se)
        if (d / "base.png").is_file():
            for p in sorted(d.glob("*.png")):
                r = np.asarray(Image.open(p).convert("RGB"), np.float32)
                assert r.shape == (96, 96, 3)
                for j in range(3):
                    controls.append(
                        dict(
                            scene=n,
                            variant=p.stem,
                            channel="RGB"[j],
                            selected=j == ch,
                            mean=r[42:54, 42:54, j].mean(),
                            ref=reference[y : y + 12, x : x + 12, j].mean(),
                        )
                    )
    table(out / "convergence.csv", rows)
    if controls:
        table(out / "controls.csv", controls)


if __name__ == "__main__":
    if sys.argv[1] == "render":
        run_series()
    elif sys.argv[1] == "control":
        control()
    else:
        report(Path(sys.argv[1]))
