"""Separate repeatable highlight structure from seed-dependent noise, in display space."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter
from audit import rgb
from evidence import table
from regions import pair, refs
from noise import windows, weights


def evidence(out):
    rows = []
    for scene, rois in windows.items():
        ref = refs(scene).parent
        pairs = {
            "old": pair("old", scene),
            "new": pair("current", scene),
            "cycles1024": [ref / "reference-1024.png", ref / "holdout.png"],
        }
        images = {label: [rgb(path) @ weights for path in paths] for label, paths in pairs.items()}
        for sigma in (0.94, 2.8):
            hp = {label: [x - gaussian_filter(x, sigma) for x in ys] for label, ys in images.items()}
            for name, x, y, w, h in rois + [("frame", 0, 0, 1920, 1080)]:
                sel = np.s_[y : y + h, x : x + w]
                first, second = [v[sel] for v in hp["cycles1024"]]
                target = (first + second) / 2
                # Uncorrelated, zero-mean noise has zero expected cross power.
                # Cross power can be negative in a small, almost flat region.
                power = float(np.mean(first * second))
                for version, parts in hp.items():
                    a, b = [v[sel] for v in parts]
                    mean = (a + b) / 2
                    contrast = float(np.mean(a * b))
                    rows.append(
                        dict(
                            scene=scene,
                            roi=name,
                            sigma=sigma,
                            version=version,
                            mean_luma=np.mean([v[sel].mean() for v in images[version]]),
                            cross_power=contrast,
                            ref_power=power,
                            stable_rms=contrast**0.5 if contrast > 0 else None,
                            gain_to_ref=(
                                float(np.mean(mean * target)) / power
                                if version != "cycles1024" and power > 0
                                else None
                            ),
                            grain=float(np.mean((a - b) ** 2) / 2) ** 0.5,
                        )
                    )
    table(out / "structure.csv", rows)


if __name__ == "__main__":
    evidence(Path(sys.argv[1]))
