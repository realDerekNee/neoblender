"""Locate spatial disagreements on an unchanged film. No resampling or fitting.

The mean of (candidate-A)*(candidate-B) removes the common reference noise
floor in expectation when A and B have independent sample noise. Candidate
noise stays in the statistic. Use gate.py for the actual quality decision.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def pixels(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.float64)


def measure(x, a, b, baseline, columns=8, rows=6):
    if len(x.shape) != 3 or x.shape[2] != 3 or any(y.shape != x.shape for y in (a, b, baseline)):
        raise ValueError("expected four RGB films of the same size")
    h, w = x.shape[:2]
    if not 1 <= columns <= w or not 1 <= rows <= h:
        raise ValueError("empty cells")
    signal = (x-a)*(x-b)
    excess = signal - (baseline-a)*(baseline-b)
    delta = x - (a+b)/2
    cells = []
    for i in range(rows):
        for j in range(columns):
            box = [j*w//columns, i*h//rows, (j+1)*w//columns, (i+1)*h//rows]
            region = np.s_[box[1]:box[3], box[0]:box[2]]
            cells.append(dict(box=box, bias=delta[region].mean((0, 1)).tolist(),
                              mse=signal[region].mean(), excess=excess[region].mean()))
    return dict(mse=signal.mean(), excess=excess.mean(), bias=delta.mean((0, 1)).tolist(),
                cells=sorted(cells, key=lambda row: -row["excess"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cycles", type=Path)
    p.add_argument("candidates", type=Path, nargs="+")
    args = p.parse_args()
    a, b, baseline = (pixels(args.cycles / f"{k}.png") for k in ("refA", "refB", "cycles"))
    if np.array_equal(a, b):
        raise ValueError("expected independent references")
    results = {str(k): measure(pixels(k), a, b, baseline) for k in args.candidates}
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
