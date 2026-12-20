"""Compare timed films to a disjoint two-seed Cycles reference.

Scores use *individual* low-spp frames, never their averaged image. Both
reference images and both low-spp baselines keep all four source layers.
Run only after native EXR output, in a process separate from capture.
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion

from compare import channel_scores, matte_scores, metrics
from composite import composite
from film import read_exr


FINAL = "Composite.Combined"
FG = "Foreground.Combined"
BG = "Background.Combined"
FOG = ["Fog_foreground.Combined", "Fog_background.Combined"]


def mean(a):
    return float(np.mean(a, dtype=np.float64))


def rms(a):
    return mean(np.square(a, dtype=np.float64)) ** 0.5


def pair(a, b):
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("unaligned or nonfinite pair")
    return (a * 0.5 + b * 0.5).astype(np.float32)


def error_budget(high, low):
    """Independent replicas estimate random and reproducible error separately.

    A and B are low-budget individual films, H is the mean of H0 and H1.
    E[(A-H)(B-H)] = bias^2 + Var(H) under independence. The unbiased
    squared estimate can be negative and is retained alongside its magnitude.
    """
    truth = pair(*high)
    level = rms(truth)
    if not level:
        raise ValueError("relative quality needs a nonzero reference")
    middle = pair(*low)
    residuals = [x - truth for x in low]
    floor = rms(high[0] - high[1]) * 0.5
    random = rms(low[0] - low[1]) / 2**0.5
    bias2 = mean(np.multiply(*residuals, dtype=np.float64)) - floor**2
    errors = [rms(e) for e in residuals]
    err = mean(np.square(errors)) ** 0.5
    # Cross-reference products remove the common MSE floor without
    # smoothing either engine. Keep signed estimates, even when negative.
    intrinsic = mean(np.multiply(*high, dtype=np.float64))
    cross = [mean(np.multiply(x-high[0], x-high[1], dtype=np.float64)) for x in low]
    separate = [mean([mean(np.square(x-h, dtype=np.float64)) for x in low])**.5 / rms(h)
                if rms(h) else None for h in high]
    row = dict(
        pixels=int(truth.size // truth.shape[-1]),
        ref_rms=level, ref_mean_noise_rms=floor, ref_mean_noise_rel=floor / level,
        ref_seed_gap_rel=2 * floor / level, seed_a_nrmse=errors[0] / level,
        seed_b_nrmse=errors[1] / level, individual_nrmse=err / level, individual_rmse=err,
        single_noise_rel=random / level, systematic_mse_rel=bias2 / level**2,
        systematic_rms_rel=max(0, bias2)**0.5 / level,
        ref_a_nrmse=separate[0], ref_b_nrmse=separate[1],
        cross_mse_rel=mean(cross) / intrinsic if intrinsic > 0 else None,
        cross_nrmse=(max(0, mean(cross)) / intrinsic)**.5 if intrinsic > 0 else None,
        reference_share_of_mse=floor**2 / err**2 if err else None,
        signed_energy_delta=mean(middle - truth) / mean(truth) if mean(truth) else None,
        reference_mean=mean(truth), actual_mean=mean(middle),
    )
    for ch, key in enumerate("rgb"[:truth.shape[-1]]):
        row[key + "_delta"] = mean(middle[..., ch] - truth[..., ch])
    return row


def box_average(a, side=8):
    h, w, c = a.shape
    h, w = h // side, w // side
    return a[:h*side, :w*side].reshape(h, side, w, side, c).mean((1, 3))


def regions(high):
    h, w = high[0][FINAL].shape[:2]
    if w < 960 or w != 2*h:
        raise ValueError("use the original 2:1 camera, at least 960 pixels wide")
    y, x = np.ogrid[:h, :w]
    x, y = (x + .5) * 960 / w, (y + .5) * 480 / h
    # Source-layer coordinates before the compositor's horizontal flip.
    def rect(x0, y0, x1, y1):
        return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

    yield "composite", FINAL, None
    yield "foreground", FG, None
    yield "face", FG, rect(324, 155, 486, 305)
    yield "cheek", FG, rect(363, 258, 422, 288)
    yield "ponytail", FG, rect(102, 86, 174, 207)
    yield "hand", FG, rect(585, 376, 688, 397)
    yield "background", BG, None
    yield "foliage", BG, rect(455, 267, 586, 418)
    for k in FOG:
        name = k.split(".")[0]
        yield name, k, None
        coverage = high[0][name+".Depth"][..., 0] < 1e9
        ring = binary_dilation(coverage, iterations=3) ^ binary_erosion(coverage, iterations=3)
        if np.any(ring):
            yield name+"_edge", k, ring


def stability(high):
    for name, key, mask in regions(high):
        a, b = (r[key][..., :3] for r in high)
        if mask is not None:
            a, b = a[mask], b[mask]
        truth = pair(a, b)
        norm = rms(truth)
        if not norm:
            continue
        scale = rms(a-b) * .5 / norm
        block_noise = None
        if mask is None:
            block_noise = .5 * rms(box_average(a-b)) / rms(box_average(truth))
        yield dict(region=name, mean_noise_rel=scale, seed_gap_rel=2*scale,
                   energy_gap=(mean(a)-mean(b))/mean(truth) if mean(truth) else None,
                   block8_noise_rel=block_noise, noise_lt_6pct=scale <= .06)


def csv_file(path, rows):
    rows = list(rows)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def reference(paths):
    settings = [json.loads((d/"reference.json").read_text()) for d in paths]
    fixed = ("frame", "blender", "size", "layers", "denoise", "adaptive", "compositor", "metal_devices")
    if any(a[k] != settings[0][k] for a in settings for k in fixed):
        raise ValueError("reference settings differ")
    if len({a["seed"] for a in settings}) != len(settings) or len({a["samples"] for a in settings[:2]}) != 1:
        raise ValueError("distinct seeds and equal reference budgets required")
    if (settings[0]["samples"] < 512 or settings[0]["size"][0] < 960
            or settings[0]["denoise"] or settings[0]["adaptive"] or not settings[0]["compositor"]):
        raise ValueError("reference requires 960+, 512+ spp, compositor and fixed raw samples")
    graph = json.loads((paths[0]/"graph.json").read_text())
    images = []
    for d, meta in zip(paths, settings, strict=True):
        if json.loads((d/"graph.json").read_text()) != graph:
            raise ValueError("source graph mismatch")
        x = read_exr(d/"cycles.exr")
        x[FINAL] = read_exr(d/"blender.exr")[""]
        if list(x[FINAL].shape[1::-1]) != meta["size"]:
            raise ValueError("reference resolution mismatch")
        if images and set(x) != set(images[0]):
            raise ValueError("reference channel inventory mismatch")
        images.append(x)
    if np.array_equal(images[0][FINAL], images[1][FINAL]):
        raise ValueError("seed change produced identical composite")
    return settings, images, graph


def score(out, refs, trials=None):
    out.mkdir(parents=True, exist_ok=True)
    settings, images, graph = reference(refs)
    high = images[:2]
    csv_file(out/"reference.csv", stability(high))
    graph_scores = []
    for meta, img in zip(settings, images, strict=True):
        seen = Counter()
        replay = composite(graph, {k: v for k, v in img.items() if k != FINAL}, seen)
        graph_scores.append(dict(seed=meta["seed"], spp=meta["samples"], **metrics(replay[..., :3], img[FINAL][..., :3])))
    csv_file(out/"graph.csv", graph_scores)
    if not trials:
        return
    if len(images) != 4 or settings[2]["samples"] != settings[3]["samples"]:
        raise ValueError("two matched low-spp baselines required")
    if settings[2]["samples"] >= settings[0]["samples"]:
        raise ValueError("reference needs more samples than the timed runs")
    paired = {"Cycles": images[2:], "Neo": []}
    passes = []
    binaries = set()
    for d, meta in zip(trials, settings[2:], strict=True):
        report = json.loads((d/"layer-report.json").read_text())
        if (report["transport"] != "Metal" or [r["layer"] for r in report["enabled"]] != meta["layers"]
                or report["frame"] != meta["frame"]):
            raise ValueError("unexpected layer or transport")
        for i, layer in enumerate(graph["layers"]):
            if not layer["enabled"]:
                continue
            runtime = json.loads((d / str(i) / "time.json").read_text())
            binaries.add(runtime["renderer_sha256"])
            src = runtime["capture"]
            if (src["source_sha256"] != graph["source_sha256"]
                    or src["job"]["view_layer"] != layer["name"]
                    or src["job"]["height"] != meta["size"][1] or runtime["trace_seconds"] <= 0):
                raise ValueError("timing record belongs to another capture")
            if any(runtime[k] != meta[q] for k, q in [("seed", "seed"), ("spp", "samples")]):
                raise ValueError("timed run does not match baseline seed and samples")
        native = read_exr(d/"neo.exr")
        if not set(high[0]).issubset(native):
            raise ValueError("missing source passes")
        paired["Neo"].append(native)
    if len(binaries) != 1:
        raise ValueError("mixed native binaries")
    for label, frames in paired.items():
        for idx, img in enumerate(frames):
            for hi, ref in enumerate(high):
                for row in (*channel_scores(img, ref), *matte_scores(img, ref)):
                    passes.append(dict(engine=label, seed=settings[idx+2]["seed"],
                                       ref_seed=settings[hi]["seed"], **row))
    csv_file(out/"passes.csv", passes)
    results = []
    for name, key, mask in regions(high):
        def cut(group):
            return [x[key][..., :3] if mask is None else x[key][..., :3][mask] for x in group]
        rows = {engine: error_budget(cut(high), cut(frames)) for engine, frames in paired.items()}
        neo, cy = rows["Neo"], rows["Cycles"]
        for engine, row in rows.items():
            results.append(dict(region=name, engine=engine, **row,
                error_pass=neo["individual_nrmse"] <= cy["individual_nrmse"],
                ref_a_pass=neo["ref_a_nrmse"] <= cy["ref_a_nrmse"],
                ref_b_pass=neo["ref_b_nrmse"] <= cy["ref_b_nrmse"],
                both_seeds_pass=all(neo[k] <= cy[k] for k in ("seed_a_nrmse", "seed_b_nrmse")),
                noise_pass=neo["single_noise_rel"] <= cy["single_noise_rel"]))
    csv_file(out/"quality.csv", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--high", nargs=2, type=Path, required=True)
    p.add_argument("--low", nargs=2, type=Path)
    p.add_argument("--neo", nargs=2, type=Path)
    a = p.parse_args()
    if bool(a.low) != bool(a.neo):
        p.error("provide both --low and --neo for timed comparisons")
    score(a.out, a.high + (a.low or []), a.neo)
