"""Keep the old material masks and the film-space crop fixed across revisions."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from material_scores import material_ids
from proof import layout, load, view
from quality import FG, FINAL, csv_file, error_budget, mean, pair, regions


def stable_masks(previous):
    groups = []
    for directory in previous:
        graph = json.loads((directory / "graph.json").read_text())
        index = next(i for i, layer in enumerate(graph["layers"]) if layer["name"] == "Foreground")
        groups.append(material_ids(directory / str(index)))
    (names, a), (other, b) = groups
    if names != other or a.shape != b.shape:
        raise ValueError("inconsistent baseline identities")
    for name in ("ellie.head", "ellie.denim_inside", "bird.body"):
        index = next(key for key, value in names.items() if value == name)
        mask = (a == index) & (b == index)
        if not mask.any():
            raise ValueError(f"empty region {name}")
        yield name, mask


def analysis(a):
    display = view(a.config)
    groups = {name: [load(d, native) for d in paths]
              for name, paths, native in (("Reference", a.high, False), ("R2", a.previous, True),
                                          ("Neo", a.neo, True), ("Cycles", a.low, False))}
    masks = {name: m for name, key, m in regions(groups["Reference"]) if name in ("face", "cheek")}
    masks.update(stable_masks(a.previous))
    a.out.mkdir(parents=True, exist_ok=True)
    rows, pictures = [], []
    for key in (FG, FINAL):
        linear = {name: [r[key][..., :3] for r in runs] for name, runs in groups.items()}
        avg = {label: pair(*runs) for label, runs in linear.items()}
        codes = {label: np.asarray(display(z), np.float32) for label, z in avg.items()}
        ref = avg["Reference"]
        for label in ("R2", "Neo", "Cycles"):
            delta = codes[label] - codes["Reference"]
            all_mse = mean([mean(np.square(x-ref, dtype=np.float64)) for x in linear[label]])
            for area, source in masks.items():
                mask = source[:, ::-1] if key == FINAL else source
                e = error_budget([x[mask] for x in linear["Reference"]], [x[mask] for x in linear[label]])
                error = delta[mask]
                rgb = error.mean(0, dtype=np.float64)
                rows.append(dict(stage=key, engine=label, area=area, **e, filmic_r=rgb[0], filmic_g=rgb[1],
                                 filmic_b=rgb[2], filmic_mae=mean(abs(error)),
                                 filmic_p95_abs=np.percentile(abs(error), 95),
                                 mse_share=e["individual_rmse"]**2*mask.sum()/(all_mse*mask.size) if all_mse else 0))
        # Keep the exact rectangular face crop on each side of the Flip X.
        face = masks["face"]
        def zoom(x, mask, scale):
            ys, xs = np.where(mask)
            cx, cy = (int(np.median(z)) for z in (xs, ys))
            left, top = max(0, min(x.shape[1]-162, cx-80)), max(0, min(x.shape[0]-150, cy-74))
            if key == FINAL:
                left = x.shape[1] - left - 162
            crop = x[top:top+150, left:left+162]
            return Image.fromarray(np.uint8(np.clip(crop, 0, 255))).resize((162*scale, 150*scale), Image.Resampling.NEAREST)
        def row(mask, scale):
            return [zoom(x, mask, scale) for x in (codes["Reference"], codes["R2"], codes["Neo"],
                                                    4 * abs(codes["Neo"] - codes["Reference"]))]
        pictures.append(row(face, 3))
        if key == FG:
            layout(a.out / "materials.png", [row(masks[k], 2) for k in ("ellie.denim_inside", "bird.body")],
                   ["Cycles   /   2 × 512", "Neo R2   /   2 × 16", "Neo   /   2 × 16", "Absolute difference   × 4"],
                   ["Inner denim     ·     prior material mask center", "Bird body     ·     prior material mask center"])
        else:
            frames = []
            for i in range(2):
                samples = [np.asarray(display(linear[k][i]), np.float32) for k in ("Cycles", "Neo")]
                frames.append([zoom(x, face, 2) for x in
                               (codes["Reference"], *samples, 4 * abs(samples[1]-codes["Reference"]))])
            labels = []
            for d in a.low:
                meta = json.loads((d / "reference.json").read_text())
                labels.append(f"Seed {meta['seed']}     ·     Cycles {meta['samples']} spp     ·     Neo 16 spp")
            layout(a.out / "single-face.png", frames, ["Cycles   /   2 × 512", "Cycles   /   single", "Neo   /   single",
                                                       "Neo absolute difference   × 4"], labels)
    csv_file(a.out / "fixed-masks.csv", rows)
    layout(a.out / "face.png", pictures, ["Cycles   /   2 × 512", "Neo R2   /   2 × 16", "Neo   /   2 × 16",
                                          "Neo absolute difference   × 4"],
           ["Foreground     ·     linear seed average, then Filmic     ·     nearest 3×",
            "Final compositor output     ·     Flip X     ·     identical display transform"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("config", type=Path)
    for arg in ("high", "previous", "neo", "low"):
        p.add_argument("--"+arg, type=Path, nargs=2, required=True)
    analysis(p.parse_args())
