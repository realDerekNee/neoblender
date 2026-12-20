"""Measure raw linear error before AgX and denoising on the frozen R8 pilot."""

from io import BytesIO
import numpy as np
from replay10 import at, fields, hero, sha, dump, base
from restore8 import decode


def averages(data):
    return at(data, 720, 690, 244, 124).mean(axis=(0, 1), dtype=np.float64)


def analyze():
    rows = []
    for i in [1, 31, 36, 56]:
        t = hero("perfume", i)
        packed = t.with_name("mean.npy.v8z")
        image = (
            np.load(BytesIO(decode(packed.read_bytes())))
            if packed.exists()
            else np.load(t.with_name("mean.npy"))
        )
        ref = averages(image[::-1])
        stem = base / f"captures/glass/perfume-{i}"
        raw, denoised, n = fields(stem)
        r = averages(raw)
        v = averages(denoised)
        for k, label in enumerate("RGB"):
            rows.append(
                dict(
                    frame=i,
                    channel=label,
                    reference=ref[k],
                    raw=r[k],
                    denoised=v[k],
                    before_pct=100 * (r[k] / ref[k] - 1),
                    after_pct=100 * (v[k] / ref[k] - 1),
                    mean_spp=averages(n),
                    raw_sha256=sha(stem.with_suffix(".aov")),
                    reference_png=sha(t),
                )
            )
    dump(base / "body-linear.csv", rows)


if __name__ == "__main__":
    analyze()
