"""Compare independent stock deliveries before encoding (hashes) and after decoding (pixels)."""

import numpy as np
from audit import read, keys, p, write
from grade11 import g


def compare():
    scores = []
    rows = []
    for k in keys:
        auto = read(k)
        if "native" not in auto:
            continue
        base = read(k + "-64")

        def hashes(x):
            return [f["sha"] for grp in x["native"]["groups"] for f in grp["frames"]]

        raw = [a == b for a, b in zip(hashes(base), hashes(auto), strict=True)]
        group = []
        for i, (a, b) in enumerate(zip(g.frames(p / f"{k}-64.mp4"), g.frames(p / f"{k}.mp4"), strict=True)):
            diff = np.abs(a.astype("i2") - b.astype("i2")).max(axis=2)
            delta = g.assess6.luma(a.astype("f")) - g.assess6.luma(b.astype("f"))
            tile = np.abs(delta).reshape(27, 40, 48, 40).mean((1, 3))
            group.append(
                dict(
                    scene=k,
                    frame=i,
                    raw_equal=int(raw[i]),
                    rgb_pixels_changed=int(np.count_nonzero(diff)),
                    max_rgb_channel=int(diff.max()),
                    mean_absolute_y=float(abs(delta).mean()),
                    peak_tile=float(tile.max()),
                    pixels_over_8=int((abs(delta) > 8).sum()),
                )
            )
        rows.extend(group)
        worst = max(group, key=lambda x: x["mean_absolute_y"])
        scores.append(
            dict(
                scene=k,
                raw_equal_frames=sum(raw),
                equal_decodes=sum(x["rgb_pixels_changed"] == 0 for x in group),
                average_y_mae=np.mean([x["mean_absolute_y"] for x in group]),
                peak_y_mae=worst["mean_absolute_y"],
                worst=worst["frame"],
                max_tile=max(x["peak_tile"] for x in group),
                peak_rgb=max(x["max_rgb_channel"] for x in group),
                ratio_over_8=sum(x["pixels_over_8"] for x in group) / (1920 * 1080 * 240),
            )
        )
    write("stock-repeats.csv", scores)
    write("stock-repeat-frames.csv", rows)


if __name__ == "__main__":
    compare()
