"""Revisit the original mixed sensors, without selecting them using the new estimator."""

import sys
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from gate8 import p, pixels, assess6, native
from diagnose8 import sample, yy
from film8 import store

scene = "classroom"


def luma(a):
    return assess6.luma(a.astype("f"))


def audit(tag, verify=False):
    bins = {}
    for i in (16, 103, 229):
        with np.load(p / f"observations-{i:03}.npz") as data:
            idx = data["index"]
            old = luma(data["images"][-1])
        truth = luma(assess6.read("truth", scene, i)[0])
        stock = sample(luma(native("base64", scene, i)))[idx]
        proposal = sample(luma(pixels(tag, scene, i, archive=verify)))[idx]
        e = np.abs(np.stack([stock, old, proposal]) - sample(truth)[idx])
        front = sample(yy)[idx] >= 640
        edge = sample(maximum_filter(truth, 3) - minimum_filter(truth, 3))[idx] >= 24
        for name, mask in (
            ("mixed", front),
            ("edge", front & edge),
            ("loss", front & edge & (e[1] > e[0])),
        ):
            for key in (i, "all"):
                bins.setdefault((key, name), []).append(e[:, mask])
    rows = []
    for (i, name), frames in bins.items():
        x = np.concatenate(frames, axis=1)
        row = dict(frame=i, group=name, n=x.shape[1])
        for method, errors in zip(("base", "multi", "fallback"), x, strict=True):
            row[method] = errors.mean(dtype="f8")
            row[method + "_p95"] = np.percentile(errors.astype("f8"), 95)
        row["lower_vs_multi"] = float((x[2] < x[1]).mean())
        rows.append(row)
        if i == "all":
            print("edge test", tag, name, x.shape[1], *x.mean(1))
    store(verify, tag + "-edges", rows)


if __name__ == "__main__":
    audit(sys.argv[1], "--verify" in sys.argv)
