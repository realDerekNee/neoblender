"""Local errors, independent seed verification, and a reflection edge metric."""

from pathlib import Path
import sys
from audit import blocks, rgb
from evidence import table
from lease import root
from capture import base, film
import numpy as np
from scipy.ndimage import gaussian_filter

old = Path("target/vol3/film")


def refs(n):
    return root / "hero" / n / "reference-2048.png"


def pair(version, n):
    return [next((base / "repeat" / version / str(s) / n).glob("*.png")) for s in (1789, 8737)]


def red(out):
    n = "crescent"
    b = rgb(refs(n))
    data = []
    # A full rectangle containing both bright facets. Keep old point and a
    # second nearby point which was missed by the scalar estimator.
    y, x = np.mgrid[0:1080:12, 0:1920:12]
    fold = (x >= 684) & (x < 828) & (y >= 552) & (y < 720)
    error = blocks(rgb(old / n / "035.png") - b)
    selected = fold & (error[:, :, 0] >= 12)
    for version in ["old", "current"]:
        for path, seed in zip(
            [(old if version == "old" else film) / n / "035.png", *pair(version, n)], [42, 1789, 8737]
        ):
            a = rgb(path)
            diff = blocks(a - b)
            for label, mask in [
                ("original", (x == 744) & (y == 612)),
                ("lower", (x == 780) & (y == 672)),
                ("all_fold", fold),
                ("old_red_area", selected),
            ]:
                d = diff[mask]
                red = d[:, 0]
                data.append(
                    dict(
                        version=version,
                        seed=seed,
                        region=label,
                        count=int(mask.sum()),
                        red=red.mean(),
                        green=d[:, 1].mean(),
                        blue=d[:, 2].mean(),
                        red_mae=np.abs(red).mean(),
                        red_abs_p95=np.percentile(abs(red), 95),
                        red_abs_max=abs(red).max(),
                    )
                )
    table(out / "fold.csv", data)
    print(
        "fold",
        [
            (r["version"], r["seed"], round(float(r["red"]), 2), round(float(r["red_mae"]), 2))
            for r in data
            if r["region"] == "old_red_area"
        ],
    )

    # Tripwire against the original large red bias. Verify both directions.
    def passes(version):
        vals = [r for r in data if r["version"] == version and r["region"] == "old_red_area"]
        return max(r["red_mae"] for r in vals) < 6

    assert not passes("old") and passes("current")


def stairs(out):
    # Different art direction. Measure long horizontal edges *inside* the
    # original right-side patch below the fill line, not at the silhouette.
    rows = []
    for name, path in [
        ("old", old / "flask/035.png"),
        ("original_cycles_128", root / "check/flask_orig/reference-128.png"),
        ("new", film / "rose_feet/035.png"),
        ("new_cycles_2048", refs("rose_feet")),
    ]:
        a = rgb(path)
        y = a @ np.array([0.2126, 0.7152, 0.0722], np.float32)
        f = gaussian_filter(y, 1.4)
        # Count rows containing a sustained step rather than individual noisy pixels.
        d = f[531:687, 965:1215] - f[527:683, 965:1215]

        def run(m):
            v = np.flatnonzero(np.diff(np.r_[False, m, False]))
            return max((v[1::2] - v[::2]), default=0)

        widths = np.array([max(run(q > 8), run(q < -8)) for q in d])
        rows.append(
            dict(
                image=name,
                width=int(widths.max()),
                rows24=int((widths >= 24).sum()),
                rows48=int((widths >= 48).sum()),
                p99_vertical=np.percentile(abs(d), 99),
            )
        )
    print("steps", rows)
    table(out / "stairs.csv", rows)
    assert rows[0]["rows24"] >= 24 and rows[1]["rows24"] >= 24
    assert rows[2]["rows24"] == rows[3]["rows24"] == 0 and rows[2]["width"] <= 8


def shoulder(out):
    n = "perfume"
    ref = rgb(refs(n))
    rows = []
    files = [
        (v, seed, path)
        for v, d in [("old", old), ("current", film)]
        for seed, path in zip([42, 1789, 8737], [d / n / "035.png", *pair(v, n)])
    ]
    for mode in ["air", "skip", "cap"]:
        path = base / "spec" / mode / "035.png"
        if path.exists():
            assert (film / n / "035.nb").read_bytes() == path.with_suffix(".nb").read_bytes()
            files.append((mode, 42, path))
    for label, seed, path in files:
        img = rgb(path)
        diff = img - ref
        delta = blocks(diff)
        patch = abs(delta).max(axis=2)
        rows.append(
            dict(
                version=label,
                seed=seed,
                left_R=delta[32, 58, 0],
                left_G=delta[32, 58, 1],
                left_B=delta[32, 58, 2],
                left_96_mae=abs(diff[342:438, 654:750]).mean(),
                right_strip_mae=abs(diff[479:665, 1243:1287]).mean(),
                worst=patch.max(),
                over_6=int((patch > 6).sum()),
                mae=abs(diff).mean(),
                outliers=int((abs(diff).max(axis=2) > 24).sum()),
            )
        )
    table(out / "shoulder.csv", rows)


if __name__ == "__main__":
    red(Path(sys.argv[1]))
    stairs(Path(sys.argv[1]))
    shoulder(Path(sys.argv[1]))
