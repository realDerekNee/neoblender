"""Report full-stream differences separately from the 20-frame independent quality gate."""

import numpy as np
import sys
from grade10 import g, frames, read, p, new, reg


def compare(key):
    base = read(key + "-64.json")
    video = read(key + ".json")
    raw_equal = [
        a["sha"] == b["sha"]
        for v, w in zip(base["groups"], video["groups"], strict=True)
        for a, b in zip(v["encoded"]["frames"], w["encoded"]["frames"], strict=True)
    ]
    pairs = zip(frames(p / (key + "-64.mp4")), frames(p / (key + ".mp4")), strict=True)
    result = []
    for i, (left, right) in enumerate(pairs):
        delta = left.astype("i2") - right
        match = not np.any(delta)
        region = video["groups"][i // 20]["route"]
        row = dict(frame=i, route=region, raw_match=raw_equal[i], decoded_match=match)
        if match:
            row.update(rgb_mae=0.0, rgb_peak=0, y_peak_tile=0.0, y_peak_edge=0.0, over_8=0)
        else:
            err = abs(g.assess6.luma(delta.astype("f")))
            a = abs(delta)
            row.update(
                rgb_mae=float(np.mean(a, dtype="f8")),
                rgb_peak=int(np.max(a)),
                y_peak_tile=float(np.max(err.reshape(27, 40, 48, 40).mean(axis=(1, 3), dtype="f8"))),
                y_peak_edge=float(
                    max(x.mean(dtype="f8") for x in (err[0], err[-1], err[:, 0], err[:, -1]))
                ),
                over_8=int(np.count_nonzero(err > 8)),
            )
        result.append(row)
    assert len(result) == 240
    g.store(key + "-residual.csv", result, "--verify" in sys.argv)
    return dict(
        scene=key,
        raw_match=sum(x["raw_match"] for x in result),
        decoded_match=sum(x["decoded_match"] for x in result),
        rgb_mae=sum(x["rgb_mae"] for x in result) / 240,
        rgb_peak=max(x["rgb_peak"] for x in result),
        peak_tile=max(x["y_peak_tile"] for x in result),
        peak_edge=max(x["y_peak_edge"] for x in result),
        over_8=sum(x["over_8"] for x in result) / (1920 * 1080 * 240),
    )


if __name__ == "__main__":
    records = []
    for key in new + reg:
        record = compare(key)
        print(record, flush=True)
        records.append(record)
    g.store("residuals.csv", records, "--verify" in sys.argv)
