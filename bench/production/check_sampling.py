"""Scene-level regressions for paired, unclipped 1080-line production probes."""

import argparse
from pathlib import Path

import numpy as np
from check_regions import REGIONS
from compare_guides import paired_probe
from compare_probes import concentration
from scipy.ndimage import gaussian_filter
from score import ROOT


def noise(probes):
    a, b = probes
    delta = (a[0] - b[0]) ** 2 * 0.5
    return dict(
        mean=float(np.mean([a[0].mean(), b[0].mean()])),
        rms=float(np.sqrt(delta.mean())),
        **concentration(delta),
    )


def check_walk(before, after):
    if before[0] != after[0]:
        raise ValueError("walk seed mismatch")
    for a, b in zip(before[1], after[1], strict=True):
        if not np.array_equal(a[1:], b[1:]):
            raise ValueError("walk changed the entry guides")
    prev, candidate = map(noise, [before[1], after[1]])
    print("old walk", prev)
    print("new walk", candidate)
    if not (
        candidate["rms"] < prev["rms"]
        and candidate["top10_fraction"] < prev["top10_fraction"]
        and abs(candidate["mean"] - prev["mean"]) < 0.01 * abs(prev["mean"])
    ):
        raise ValueError("walk failed paired noise, tail or 1% mean sanity check")


def normal_detail(planes, rect):
    x, y, u, v = rect
    n = (planes[0][2, y:v, x:u] + planes[1][2, y:v, x:u]) * 0.5
    return (n - gaussian_filter(n, (3, 3, 0))).ravel()


def skin(cycles, old, new):
    if not cycles[0] == old[0] == new[0]:
        raise ValueError("skin seed mismatch")
    for key in ("nose", "body"):
        ref, a, b = (normal_detail(planes, REGIONS["monster"][key]) for _, planes in (cycles, old, new))
        corr = np.corrcoef([ref, a, b])[0]
        print(key, "normal detail correlation", corr[1:])
        if not corr[2] > corr[1]:
            raise ValueError("skin microstructure did not improve")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("capped", type=Path)
    p.add_argument("current", type=Path)
    p.add_argument("--skin-before", type=Path)
    p.add_argument("--cycles", type=Path)
    a = p.parse_args()
    if bool(a.cycles) != bool(a.skin_before):
        p.error("supply both the pre-lattice and Cycles controls")
    previous = paired_probe(ROOT / "monster" / a.capped, "neo")
    current = paired_probe(ROOT / "monster" / a.current, "neo")
    check_walk(previous, current)
    if a.cycles:
        skin(
            paired_probe(ROOT / "monster" / a.cycles, "cycles"),
            paired_probe(ROOT / "monster" / a.skin_before, "neo"),
            current,
        )
