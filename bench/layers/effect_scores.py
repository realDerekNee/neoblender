"""Inspect shape-key flow, and isolate receiver/blocker responses by paired differences."""
import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion

from compare import metrics
from film import read_exr
from quality import csv_file, mean, rms


def films(folder):
    return [read_exr(folder / f) for f in ("neo.exr", "reference/cycles.exr")]


def thin_mattes(root):
    """Measure central pixels of each card, excluding its antialiased edge."""
    for minimum in (0, 1):
        native, ref = films(root / f"matte-{minimum}")
        for i, opacity in enumerate((0., .125, .25, .49, .51, .75, .99, 1.)):
            cut = np.s_[9:15, 12*i+3:12*i+9]
            alpha = [frame["ViewLayer.Combined"][cut][..., 3] for frame in (native, ref)]
            z = [frame["ViewLayer.Depth"][cut][..., 0] for frame in (native, ref)]
            t = 1. - opacity
            yield dict(min_transparent_bounces=minimum, opacity=opacity,
                       expected_roulette_residual=t*(1-t**.5) if minimum == 0 else 0.,
                       alpha=mean(alpha[0]), reference_alpha=mean(alpha[1]),
                       alpha_mae=mean(abs(alpha[0]-alpha[1])),
                       depth=mean(z[0]), reference_depth=mean(z[1]))


def motion(neo, cycles):
    actual, expected = (im["Hero.Vector"] for im in [neo, cycles])
    ids = [im["Hero.Object Index"][..., 0] for im in [neo, cycles]]
    yield dict(region="all", **metrics(actual, expected))
    total = np.square(actual-expected, dtype=np.float64).sum()
    same = ids[0] == ids[1]
    covered = [im["Hero.Combined"][..., 3] > 0 for im in (neo, cycles)]
    for label, mask in (("same_index", same), ("different_index", ~same),
                        ("one_sided_alpha", covered[0] ^ covered[1]),
                        ("both_positive_alpha", covered[0] & covered[1])):
        if mask.any():
            share = np.square(actual[mask]-expected[mask], dtype=np.float64).sum()
            yield dict(region=label, squared_error_share=share/total if total else None,
                       **metrics(actual[mask], expected[mask]))
    for i, label in enumerate(["rigid", "shape_key", "static"], 1):
        support = (ids[0] == i) & (ids[1] == i)
        if not support.any():
            raise ValueError("no common samples for " + label)
        for name, mask in [("matched", support), ("interior", binary_erosion(support, iterations=2))]:
            for j, field in enumerate(["prev_x", "prev_y", "next_x", "next_y"]):
                a, b = actual[mask, j], expected[mask, j]
                yield dict(region=label+"_"+name, component=field, **metrics(a, b))


def vector_outliers(neo, cycles):
    """Record every pixel whose joint four-component vector error exceeds one pixel."""
    a, b = (im["Hero.Vector"] for im in (neo, cycles))
    energy = np.square(a-b, dtype=np.float64).sum(axis=2)
    total = energy.sum()
    for y, x in zip(*np.nonzero(energy > 1), strict=True):
        row = dict(x=int(x), y=int(y), norm=energy[y, x]**.5, squared_error_share=energy[y, x]/total)
        for label, frame in (("neo", neo), ("cycles", cycles)):
            row[label+"_alpha"] = frame["Hero.Combined"][y, x, 3]
            row[label+"_id"] = frame["Hero.Object Index"][y, x, 0]
            for k, field in enumerate(["prev_x", "prev_y", "next_x", "next_y"]):
                row[label+"_"+field] = frame["Hero.Vector"][y, x, k]
        yield row


def light_delta(base, control, name):
    # Identical seeds on either side of each switch; changes in sampling
    # order can remain visible even where expected illumination is unchanged.
    for key in ("Combined", "Diffuse Direct", "Shadow Catcher"):
        key = "Hero." + key
        a, b = [x[key][..., :3] - y[key][..., :3] for x, y in zip(control, base, strict=True)]
        common_clay = (base[0]["Hero.Object Index"][..., 0] == 1) & (base[1]["Hero.Object Index"][..., 0] == 1)
        for region, mask in [("all", Ellipsis), ("clay", binary_erosion(common_clay, iterations=2))]:
            x, y = a[mask], b[mask]
            den = rms(x) * rms(y)
            yield dict(switch=name, channel=key, region=region,
                       response_rms=rms(x), reference_rms=rms(y),
                       cosine=mean(x*y)/den if den > 0 else None, **metrics(x, y))


def effects_sheet(out, base, receiver, blocker):
    """Common display ranges for link deltas and four-component motion."""
    from PIL import Image
    from proof import layout

    lines, names = [], []
    def row(label, data, scale, offset=0.):
        def image(values):
            values = np.rint(255*values.clip(0, 1)).astype(np.uint8)
            return Image.fromarray(values).resize((512, 288), Image.Resampling.NEAREST)
        a, b = data
        lines.append([image(a*scale+offset), image(b*scale+offset), image(abs(a-b)*scale*4)])
        names.append(label)

    def delta(control, key):
        return [x[key][..., :3]-y[key][..., :3] for x, y in zip(control, base, strict=True)]
    row("Catcher ratio   /   white at 2.0", [v["Hero.Shadow Catcher"][..., :3] for v in base], .5)
    row("Receiver link removed   /   change in direct diffuse, grey = 0, range ±1.5",
        delta(receiver, "Hero.Diffuse Direct"), 1/3, .5)
    row("Blocker link removed   /   change in catcher ratio, grey = 0, range ±1",
        delta(blocker, "Hero.Shadow Catcher"), .5, .5)
    for j, label in ((0, "Previous"), (2, "Next")):
        def vector(frame):
            v = frame["Hero.Vector"][..., j:j+2]
            return np.concatenate([v, np.zeros_like(v[..., :1])], axis=-1)
        row(label+"   /   vector XY in red and green, grey = 0, range ±14 px",
            [vector(f) for f in base], 1/28, .5)
    layout(out/"effects.png", lines, ["Neo", "Cycles", "Absolute difference ×4"], names)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("moving", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--receiver", type=Path)
    p.add_argument("--blocker", type=Path)
    p.add_argument("--thin", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    pair = films(args.moving)
    csv_file(args.out/"motion.csv", motion(*pair))
    csv_file(args.out/"motion-outliers.csv", vector_outliers(*pair))
    if args.thin:
        csv_file(args.out/"matte.csv", thin_mattes(args.thin))
    if args.receiver and args.blocker:
        receiver, blocker = films(args.receiver), films(args.blocker)
        csv_file(args.out/"links.csv",
                 (row for name, control in (("receiver", receiver), ("blocker", blocker))
                  for row in light_delta(pair, control, name)))
        effects_sheet(args.out, pair, receiver, blocker)
