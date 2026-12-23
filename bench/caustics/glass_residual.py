"""Offline, display-domain detail retention tests. No reference enters the candidate filters."""

import sys

import numpy as np
from glass_report import base, configs, folder, size
from glass_score import evaluate, projection
from scipy.ndimage import (
    gaussian_filter,
    maximum_filter,
    minimum_filter,
    uniform_filter,
)
from score import csvfile, load


def inputs(path, method):
    import json

    return load(json.loads((path / method / "results.json").read_text())[0]["png"])


def proposals(raw, den):
    def box(x):
        return uniform_filter(x, (5, 5, 1))

    def blur(x):
        return gaussian_filter(x, (0.8, 0.8, 0))

    yield "raw", raw
    yield "oidn", den
    yield "uniform-15", 0.15 * raw + 0.85 * den
    residual = raw - den
    hp = den - blur(den)
    amp = box(hp * hp).mean(axis=-1, keepdims=True)
    noise = box(residual * residual).mean(axis=-1, keepdims=True)
    corr = box(residual * hp).mean(axis=-1, keepdims=True)
    # Reintroduce the residual along gradients that also occur
    # in the raw pixels. Bound corrections with a local envelope.
    rate = (corr / (amp + noise + 0.00003)).clip(0, 0.25)
    low = minimum_filter(den, (3, 3, 1))
    high = maximum_filter(den, (3, 3, 1))
    yield "projection", np.clip(den + rate * hp, low, high)
    yield "selective", den + 0.3 * amp / (amp + noise + 0.00003) * residual
    yield (
        "guided-hp",
        np.clip(den + 0.25 * amp / (amp + noise + 0.00003) * (residual - blur(residual)), low, high),
    )


def measure(name, qual):
    w = size(name)[0]
    dest = base / str(w) / name
    if qual == "pilot":
        tag = "studio.t{}-st4-3072-27-42-1"
    else:
        mode, tol = configs[name]
        tag = mode + "{}-ship-3072-" + str(tol) + "-42-"
    raw = inputs(dest, tag.format(".u") + ("1" if qual != "pilot" else ""))
    den = inputs(dest, tag.format("") + ("2" if qual != "pilot" else ""))
    src = folder(name, w)
    ref = load(src / "ref.png")
    halves = [load(src / (k + ".png")) for k in ("A", "B")]
    rows = []
    for method, y in proposals(raw, den):
        r = evaluate(name, w, ref, y)
        r.update(projection(name, w, ref, y, halves))
        rows.append(dict(method=method, **r))
        print(
            name,
            method,
            *(
                round(r[key], 5)
                for key in ("psnr", "subject", "subject_contrast", "subject_p99", "receiver_p99")
            ),
            flush=True,
        )
    csvfile(dest / ("residual-" + qual + ".csv"), rows)


if __name__ == "__main__":
    measure(*sys.argv[1:])
