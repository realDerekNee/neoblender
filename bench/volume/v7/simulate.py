"""Replay the actual Metal pilot masks on diagnostic crops; exclude the crop margins."""

import numpy as np, sys
from scipy.ndimage import maximum_filter
from slot import base
from inspect_stages import W


def replay(tag):
    for n, i, box in [
        ("perfume", 31, (976, 494, 40, 104)),
        ("perfume", 36, (696, 384, 12, 12)),
        ("crescent", 36, (792, 732, 12, 12)),
    ]:
        p = np.load(base / tag / "probe" / f"{n}-{i}.npz")
        ox, oy, _, _ = p["xywh"]
        a, b, w, h = box
        roi = np.s_[b - oy : b - oy + h, a - ox : a - ox + w]
        rgb = p["raw"]
        mean = rgb @ W
        lum = rgb.max(-1)
        ess = (mean * p["spp"]) ** 2 / p["moment"].clip(1e-20)
        print(
            n,
            i,
            "effective",
            np.percentile(ess[roi], [2, 10, 50, 90, 98]).round(2),
            "peak",
            np.percentile(lum[roi], [2, 10, 50, 90, 98]).round(2),
        )
        for threshold, limit, radius in [
            (1.2, 5, 6),
            (0.85, 5, 9),
            (0.65, 6, 6),
            (0.35, 10, 6),
            (0.25, 18, 3),
            (0.3, 24, 3),
        ]:
            hit = (lum > threshold) & (ess < limit)
            total = np.zeros_like(lum, np.int16)
            for j in range(-radius, radius + 1, 3):
                for k in range(-radius, radius + 1, 3):
                    if not j and not k:
                        continue
                    total += np.roll(hit, (j, k), (0, 1))
            votes = maximum_filter(total, 3)
            print(
                threshold,
                limit,
                radius,
                int(hit[roi].sum()),
                [
                    (int((votes[12:-12, 12:-12] >= m).sum()), round(float((votes[roi] >= m).mean()), 3))
                    for m in (1, 2, 3, 5)
                ],
            )


if __name__ == "__main__":
    replay(sys.argv[1])
