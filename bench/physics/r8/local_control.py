"""Compare controlled exports to the unchanged asset, same Cycles CPU seeds."""
import csv
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]) / "ref64"
with Path(sys.argv[2]).open("w") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["control", "seed", "mean_absolute_delta", "x0_y2_R_pct", "x3_y3_B_pct"])
    for seed in (42, 83):
        def image(name):
            return np.fromfile(root / name / f"{seed}.exr.Combined.f32", "<f4").reshape(128, 228, 3).astype(float)

        a = image("base")
        for test in ("nobristle", "magenta"):
            b = image(test)

            def delta(y, x, c):
                area = np.s_[32*y:32*(y+1), 57*x:57*(x+1), c]
                return (b[area].mean() / a[area].mean() - 1.) * 100.

            writer.writerow([test, seed, np.abs(b - a).mean(), delta(2, 0, 0), delta(3, 3, 2)])
