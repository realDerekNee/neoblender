"""Attribute a single R5/R6 change to pixels. Keep the original unclipped scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from closeups import stable_masks
from material_scores import material_ids
from proof import load
from quality import FG, csv_file, pair, regions, mean


def changes(base, current, ref):
    if base.shape != current.shape or ref.shape != base.shape or base.shape[-1] != 3:
        raise ValueError("unmatched RGB arrays")
    base, current, ref = (x.reshape(-1, 3).astype(np.float64) for x in (base, current, ref))
    count = len(base)
    if not count or not all(np.isfinite(x).all() for x in (base, current, ref)):
        raise ValueError("empty or nonfinite frame")
    shift = current - base
    delta = np.square(current - ref).sum(axis=1) - np.square(base - ref).sum(axis=1)
    added = np.maximum(delta, 0)
    saved = np.maximum(-delta, 0)
    total = float(added.sum())
    k = (count+99)//100
    peak = float(np.partition(added, -k)[-k:].sum())
    return dict(pixels=count, peak_count=k, changed=mean(np.any(shift != 0, axis=1)),
                brighter=mean(shift.sum(axis=1) > 0), improved=mean(delta < 0),
                r5_mean=mean(base), r6_mean=mean(current), target_mean=mean(ref),
                r5_peak=float(base.max()), r6_peak=float(current.max()), target_peak=float(ref.max()),
                mse_added=mean(added)/3, mse_saved=mean(saved)/3, mse_net=mean(delta)/3,
                top_one_percent_of_increase=peak/total if total else None)


def attribution(before, after, truth, ids, names):
    """Aggregate before any ranking. Keep unstable, missing and hidden IDs in one row."""
    def sq(image):
        return np.square(image.astype(np.float64) - truth).mean(axis=-1)
    earlier, later = sq(before), sq(after)
    diff = later - earlier
    added, saved = np.maximum(diff, 0), np.maximum(-diff, 0)
    def share(values):
        sums = np.bincount(ids.ravel(), weights=values.ravel())
        return sums/sums.sum() if sums.sum() else sums
    old, now, up, down = map(share, [earlier, later, added, saved])
    count = np.bincount(ids.ravel())
    for i in np.argsort(-up):
        if count[i]:
            yield dict(material=names[int(i)] if i else "other or unstable", pixels=int(count[i]),
                       share_before=old[i], share_after=now[i], share_added=up[i], share_saved=down[i])


def analyze(a):
    meta = [json.loads((d/"cold.json").read_text()) for d in (a.before, a.neo)]
    if any(m["engine"] != "Neo" or m["spp"] != 16 or m["seed"] != meta[0]["seed"] for m in meta):
        raise ValueError("expected matched native captures")
    reference = [load(d) for d in a.high]
    before, after = (load(d, True) for d in (a.before, a.neo))
    if a.attribution:
        (names, x), (other, y) = [material_ids(d/"2") for d in a.previous]
        if names != other or x.shape != y.shape:
            raise ValueError("mismatched material masks")
        ids = np.where(x == y, x, 0)
        truth = pair(*[s[FG][..., :3] for s in reference])
        csv_file(a.attribution, attribution(before[FG][..., :3], after[FG][..., :3], truth, ids, names))
    stages = list(regions(reference))
    stages.extend((name, FG, mask) for name, mask in stable_masks(a.previous))
    for name, key, mask in stages:
        def cut(img):
            v = img[key][..., :3]
            return v if mask is None else v[mask]
        truth = pair(*map(cut, reference))
        yield dict(stage=key, area=name, **changes(cut(before), cut(after), truth))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "before", "neo"):
        p.add_argument(key, type=Path)
    for key in ("high", "previous"):
        p.add_argument("--"+key, type=Path, nargs=2, required=True)
    p.add_argument("--attribution", type=Path)
    args = p.parse_args()
    csv_file(args.out, analyze(args))
