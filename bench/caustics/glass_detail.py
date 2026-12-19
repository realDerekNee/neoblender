"""Local, read-only structural diagnostics. Never feed any of these into a render."""

import sys
from pathlib import Path

import numpy as np
from glass_report import base, configs, folder, out, read, regions
from scipy.ndimage import gaussian_filter
from score import csvfile, load, roi


def analyze(path):
    name = path.name
    w = int(path.parent.name)
    f = folder(name, w)
    target = f / "ref.png" if (f / "ref.png").exists() else f / "full.png"
    if not target.exists() or not (path / "scores.csv").exists():
        return

    def luma(p):
        return load(p) @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32) * 255

    r = luma(target)
    split = (f / "A.png").exists() and (f / "B.png").exists()
    a, b = (luma(f / f"{k}.png") for k in ("A", "B")) if split else (r, r)
    summary = []

    def band(im, sigma):
        u = im if sigma == 0 else gaussian_filter(im, sigma)
        return u - gaussian_filter(im, max(1.0, 2.0 * sigma))

    for zone, rect in zip(("subject", "receiver"), regions(name, w)):
        crop = roi(rect)
        reference = r[crop]
        # Split-frame gradient products remove uncorrelated reference noise.
        # Large-scale errors and bias are measured on the actual unsplit reference.
        bands = []
        for sigma in (0, 1, 2, 4, 8):
            e = band(reference, sigma)
            ab = band(a[crop], sigma) * band(b[crop], sigma)
            bands.append((sigma, e, ab.sum(dtype=np.float64)))
        for row in read(path):
            if row["tag"] == "split":
                continue
            img = luma(out / row["png"])[crop]
            delta = img - reference
            # Choose dark/mid/high strata on a 5-pixel neighbourhood, so
            # individual noisy values aren't classified as highlights.
            classes = gaussian_filter(reference, 2.0)
            rec = {"scene": name, "w": w, "tag": row["tag"], "spp": row["spp"], "roi": zone, "split": split}
            for lo, hi in ((0, 32), (32, 96), (96, 192), (192, 256)):
                values = delta[(classes >= lo) & (classes < hi)]
                rec[f"bias_{lo}"] = round(values.mean(dtype=np.float64), 5) if values.size >= 64 else ""
                rec[f"count_{lo}"] = values.size
            for sigma, e, denom in bands:
                x = band(img, sigma)
                rec[f"response_{sigma}"] = (
                    round(np.sum(x * e, dtype=np.float64) / denom, 6) if denom > 1.0e-6 else ""
                )
                low = gaussian_filter(delta, max(1.0, sigma))
                rec[f"p99_{sigma}"] = round(float(np.quantile(np.abs(low), 0.99)), 5)
            summary.append(rec)
    csvfile(path / "detail.csv", summary)
    print(w, name, len(summary), flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:] or [
        str(v.relative_to(base)) for v in sorted(base.glob("[0-9]*/*")) if v.name in configs
    ]:
        analyze(base / Path(item))
