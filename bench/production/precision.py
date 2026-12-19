"""Estimate noise from disjoint raw halves and compare portal proposals.

Use verify_display.py before scoring. For the optional paired experiment,
capture the same scene into on13, off13, on79, off79 and render 8r with
--raw-seed 13 or 79, setting NB_NO_WINDOWS=1 only for off13 and off79.
"""

import argparse
import csv
from pathlib import Path
import numpy as np
from PIL import Image
from score import ROOT, SCENES, independent_mse


def rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)


def split(a, b):
    # Each half has twice the variance of the full mean. The display
    # transform makes this a local approximation, especially near black.
    return float(np.mean(np.square(a - b), dtype=np.float64) / 4) ** 0.5


def csv_out(dest, rows):
    if rows:
        with dest.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def precision(tag, reference, dest, scenes, paired=False):
    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    pairs = []
    trials = []
    for name in scenes:
        src = ROOT / name / tag
        for e in ("neo", "cycles"):

            def image(suffix, src=src, e=e):
                return rgb(src / f"{e}_{reference}r{suffix}.png")

            delta = np.abs(image("") - image(".blender"))
            noise = split(image(".a"), image(".b"))
            rows.append(
                dict(
                    scene=name,
                    engine=e,
                    display_mae=float(delta.mean()),
                    display_max=int(delta.max()),
                    ref_noise_rgb8=noise,
                    ref_noise_psnr=20 * np.log10(255 / max(noise, 1.0e-6)),
                )
            )
            # An independent error estimate, separate from the raw gate.
            # If A and B have independent zero-mean noise around unknown L,
            # E[(I-A)(I-B)]=(I-L)^2. After AgX, noise is only approximately
            # centered. A nonpositive estimate is unresolved, not infinite PSNR.
            a, b = image(".a"), image(".b")
            for file in sorted(src.glob(e + "_*.png")):
                n = file.stem.split("_", 1)[1]
                if not n.isdigit() or not file.with_suffix(".json").is_file():
                    continue
                mse = independent_mse(Image.open(file), a, b)
                trials.append(
                    dict(
                        scene=name,
                        engine=e,
                        spp=int(n),
                        cross_mse=mse,
                        cross_psnr=-10 * np.log10(mse / (255 * 255)) if mse > 0 else "",
                    )
                )
        if paired and name in ("classroom", "flat"):
            vals = []
            for strategy in ("off", "on"):
                a, b = [rgb(ROOT / name / (strategy + str(i)) / "neo_8r.png") for i in (13, 79)]
                vals.append((split(a, b) * np.sqrt(2), float((a.mean() + b.mean()) * 0.5)))
            (off, u), (on, v) = vals
            pairs.append(
                dict(scene=name, off_rms=off, on_rms=on, rms_reduction=1 - on / off, off_mean=u, on_mean=v)
            )
    csv_out(dest / "noise.csv", rows)
    csv_out(dest / "independent.csv", trials)
    csv_out(dest / "portals.csv", pairs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("round")
    p.add_argument("reference", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--paired", action="store_true")
    p.add_argument("--scenes", nargs="+", choices=list(SCENES), default=list(SCENES))
    args = p.parse_args()
    precision(args.round, args.reference, args.out, args.scenes, args.paired)
