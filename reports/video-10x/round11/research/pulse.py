"""Post-hoc measure distinct broad impulses. Decoded RGB only."""

from stress import cases, pictures, here, audit11
import csv
import numpy as np


def signals(path):
    changes = []
    plus = []
    minus = []
    old = previous = None
    for i, x in enumerate(pictures(path)):
        y = audit11.luma(x[::4, ::4])
        if i:
            d = y - old
            changes.append(float(np.abs(d).mean()))
            if i >= 2:
                plus.append(float((np.minimum(previous, -d) > 8).mean()))
                minus.append(float((np.minimum(-previous, d) > 8).mean()))
            previous = d
        old = y
    for i in range(1, 239):
        neighbors = changes[max(i - 9, 0) : i - 1] + changes[i + 1 : i + 9]
        ratio = min(changes[i - 1], changes[i]) / max(1e-6, float(np.median(neighbors)))
        up, down = plus[i - 1], minus[i - 1]
        yield dict(
            frame=i,
            up=up,
            down=down,
            jump=ratio,
            fast=int(ratio > 1.3),
            broad=int(up >= 0.01 and up > 3 * down and ratio > 1.3),
        )


def main():
    rows = []
    for phase, movie in cases():
        if not movie.exists() and phase == "pr38":
            continue
        seq = list(signals(movie))
        results = dict(
            phase=phase,
            movie=movie.name,
            fast_count=sum(i["fast"] for i in seq),
            broad_count=sum(i["broad"] for i in seq),
            broad_frames=" ".join(str(i["frame"]) for i in seq if i["broad"]),
            max_up=max(i["up"] for i in seq),
            peak_frame=max(seq, key=lambda x: x["up"])["frame"],
        )
        rows.append(results)
        if results["broad_count"]:
            print(phase, movie.name, results["broad_frames"][:120], flush=True)
    with (here / "pulses.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
