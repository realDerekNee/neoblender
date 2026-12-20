"""Compare one timed pair and two previous revisions with a frozen double reference.

This is a single-frame diagnostic. Do not estimate systematic error from one seed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from closeups import stable_masks
from data_passes import geometry
from quality import graph_checks, paired_films, pass_checks, mask_scores
from proof import layout, load, view
from quality import FG, FINAL, box_average, check_source, csv_file, mean, pair, reference, regions, rms, stability, times


def stats(actual, target, code, baseline, mask):
    if actual.shape != target.shape or not np.isfinite(actual).all() or not np.isfinite(target).all():
        raise ValueError("unaligned or nonfinite input")
    delta = actual - target
    error = code - baseline
    total = mean(np.square(delta, dtype=np.float64))
    # A fixed low-frequency diagnostic with the same block dimensions as the
    # reference audit. Irregular masks never pad missing pixels with black.
    low4 = low8 = None
    if mask is None:
        low4 = rms(box_average(delta, 4))/rms(box_average(target, 4))
        low8 = rms(box_average(delta, 8))/rms(box_average(target, 8))
    if mask is not None:
        error, delta, target = error[mask], delta[mask], target[mask]
    red, green, blue = np.mean(error, axis=0 if mask is not None else (0, 1), dtype=np.float64)
    return dict(pixels=delta.size//3, nrmse=rms(delta)/rms(target), block4=low4, block8=low8,
                signed_energy_delta=mean(delta)/mean(target) if mean(target) else None,
                mse_share=mean(np.square(delta, dtype=np.float64))*delta.size/(actual.size*total) if total else None,
                filmic_r=red, filmic_g=green, filmic_b=blue, filmic_mae=mean(abs(error)),
                filmic_p95_abs=np.percentile(abs(error), 95))


def zoom(image, center, flipped, scale=2):
    x, y = center
    w, h = 162, 150
    left = min(max(x-81, 0), image.shape[1]-w)
    top = min(max(y-75, 0), image.shape[0]-h)
    if flipped:
        left = image.shape[1]-w-left
    crop = image[top:top+h, left:left+w]
    return Image.fromarray(np.uint8(np.clip(crop, 0, 255))).resize((w*scale, h*scale), Image.Resampling.NEAREST)


def fog_edges(high, frames):
    """Keep both reference depth masks independent of the test image."""
    for name, key, ring in regions(high):
        if not name.endswith("_edge"):
            continue
        depth = key.replace(".Combined", ".Depth")
        a, b = [x[depth][..., 0] < 1.e9 for x in high]
        ref = pair(high[0][key], high[1][key])
        for label, sample in frames.items():
            rgb = sample[key][..., :3] - ref[..., :3]
            scale = float(np.sum(rgb[ring], dtype=np.float64))
            for part, mask in (("inside", a & b), ("unstable", a ^ b), ("outside", ~a & ~b)):
                cut = mask & ring
                if not cut.any():
                    continue
                yield dict(region=name, engine=label, part=part, pixels=int(cut.sum()),
                           delta_sum=float(np.sum(rgb[cut], dtype=np.float64)),
                           share_of_signed_delta=float(np.sum(rgb[cut], dtype=np.float64))/scale if scale else None,
                           reference_rgb=mean(ref[cut, :3]), actual_rgb=mean(sample[key][cut, :3]),
                           reference_alpha=mean(ref[cut, 3]), actual_alpha=mean(sample[key][cut, 3]),
                           depth_hit_fraction=mean(sample[depth][cut, 0] < 1.e9))


def analysis(a):
    display = view(a.config)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    paths = [*a.high, a.cycles]
    settings, images, graph = reference(paths)
    seed = settings[-1]["seed"]
    old = next(d for d in a.previous if d.name == f"neo-{seed}")
    graph_checks(out, settings, images, graph)
    graph = check_source(graph, paths, [a.neo, a.before], a.source)
    paired = paired_films(graph, [a.neo], settings, images, True)
    pass_checks(out, settings, images[:2], paired)
    csv_file(out/"masks.csv", (row for name, key, mask in regions(images[:2]) if name.endswith("_edge")
                               for row in mask_scores(name, key, mask, images[:2], paired)))
    for path in (a.before, a.neo):
        meta = json.loads((path/"cold.json").read_text())
        if meta["seed"] != seed or meta["spp"] != 16 or len({r["renderer_sha256"] for r in meta["layers"]}) != 1:
            raise ValueError("mismatched native runs")
    if meta.get("transport") != "r6-product":
        raise ValueError("expected a native R6 product receipt")
    for layer in meta["layers"]:
        limits = layer["capture"]["effective_limits"]
        if limits["clamp"] != [0, 0] or limits["blur"] or limits["bounces"][1] != 8:
            raise ValueError("unexpected product settings")
    clocks = list(times(settings, [a.neo], wall=True))
    csv_file(out/"timing.csv", clocks)
    csv_file(out/"reference.csv", stability(images[:2]))
    groups = {"R2": load(old, True), "R5": load(a.before, True), "R6": paired["Neo"][0], "Cycles": images[2]}
    csv_file(out/"data-passes.csv", (dict(engine=engine, reference=settings[i]["seed"], **row)
                                     for engine, frames in groups.items()
                                     for i, ref in enumerate(images[:2]) for row in geometry(frames, ref)))
    labels = ["Cycles   /   2 x 512", "R2   /   16", "R5   /   16", "R6   /   16", "R6 absolute difference   x 4"]
    csv_file(out/"fog-edges.csv", fog_edges(images[:2], groups))
    masks = list(regions(images[:2]))
    masks += [(name, FG, mask) for name, mask in stable_masks(a.previous)]
    masks += [(name, FINAL, mask[:, ::-1]) for name, stage, mask in masks if stage == FG and mask is not None]
    scores, faces, materials = [], [], []
    for key in dict.fromkeys(row[1] for row in masks):
        target = pair(*[sample[key][..., :3] for sample in images[:2]])
        baseline = np.asarray(display(target), np.float32)
        codes = {}
        for engine, frames in groups.items():
            actual = frames[key][..., :3]
            codes[engine] = np.asarray(display(actual), np.float32)
            for area, stage, mask in masks:
                if key == stage:
                    scores.append(dict(engine=engine, stage=key, area=area,
                                       **stats(actual, target, codes[engine], baseline, mask)))
        if key not in (FG, FINAL):
            continue
        residual = 4 * abs(codes["R6"] - baseline)
        planes = [baseline, codes["R2"], codes["R5"], codes["R6"], residual]
        faces.append([zoom(x, (405, 230), key == FINAL) for x in planes])
        if key == FG:
            for name in ("ellie.denim_inside", "bird.body"):
                mask = next(m for k, s, m in masks if k == name and s == key)
                center = tuple(int(np.median(z)) for z in reversed(np.where(mask)))
                materials.append([zoom(x, center, False) for x in planes])
        else:
            r = [baseline, codes["Cycles"], codes["R6"], residual]
            row = [Image.fromarray(np.uint8(np.clip(x, 0, 255))) for x in r]
            caption = ["Cycles     2 x 512 spp", f"Cycles     {settings[-1]['samples']} spp",
                       "Neo R6     16 spp", "R6 absolute difference     x 4"]
            layout(out/"final.png", [row[:2], row[2:]], ["Reference / R6", "Timed Cycles / R6 residual"],
                   ["     vs     ".join(caption[:2]), "     vs     ".join(caption[2:])])
            layout(out/"timed-face.png", [[zoom(x, (405, 230), True) for x in r]], caption,
                   [f"Seed {seed}     /     Filmic     /     final output"])
    layout(out/"face.png", faces, labels, [f"Foreground   /   seed {seed}", "Composite   /   Flip X"])
    layout(out/"materials.png", materials, labels, ["Inside denim", "Bird body"])
    csv_file(out/"regions.csv", scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "config", "source", "before", "neo", "cycles"):
        p.add_argument(key, type=Path)
    for key in ("high", "previous"):
        p.add_argument("--"+key, type=Path, nargs=2, required=True)
    analysis(p.parse_args())
